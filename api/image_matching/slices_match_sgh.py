################################################################
#################### image_matching (2.0.1) ####################
################################################################

import cv2
import PIL
import scipy
import shutil
import openslide
import threading
import numpy as np
import networkx as nx
import tensorflow as tf


import os
default_n_threads = 100
os.environ['OPENBLAS_NUM_THREADS'] = f"{default_n_threads}"
os.environ['MKL_NUM_THREADS'] = f"{default_n_threads}"
os.environ['OMP_NUM_THREADS'] = f"{default_n_threads}"

from loguru import logger
from heapq import nsmallest
from tifffile import tifffile
from scipy.spatial import distance
from scipy.interpolate import griddata
from sklearn.neighbors import NearestNeighbors
# from concurrent.futures import ThreadPoolExecutor, as_completed


import cross_detection.cross_match_sgh as c_m
from src.slide import PySlide, TileGenerator
from src import utility_functions, parser_input
#V3
logger.info("loading 1/2 model...")
model = tf.keras.layers.TFSMLayer("models/p_model", call_endpoint='serving_default')
logger.info("loading 2/2 model...")
model_grid = None
sp_sg_matcher = None
if os.path.exists("models/grid_model/grid_model.h5"):
    model_grid = tf.keras.models.load_model("models/grid_model/grid_model.h5", compile=False)
    logger.info("models loaded!")
else:
    logger.warning("grid_model.h5 not found — trying SuperPoint+SuperGlue fallback...")
    try:
        from models.grid_model.sp_sg_matcher import load_matcher
        sp_sg_matcher = load_matcher()
        if sp_sg_matcher is not None:
            logger.info("SuperPoint+SuperGlue loaded as grid model replacement!")
        else:
            logger.warning("SuperPoint+SuperGlue weights not found — grid matching disabled")
    except Exception as e:
        logger.warning(f"Could not load SuperPoint+SuperGlue: {e} — grid matching disabled")

#tissue extraction args
class Namespace:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

tissue_ex_args=Namespace(
        svs='no path set yet', 
        patch_size=512, 
        method='graph', 
        format='png', 
        thres=0.5, 
        info='verbose', 
        output='output/', 
        save_patches=True, 
        save_blank=False, 
        save_nonsquare=False, 
        save_tilecrossed_image=False, 
        save_mask=True, 
        output_downsample=16, 
        mask_downsample=32, 
        tilecross_downsample=16, 
        test_downsample=16, 
        npatches=1000, 
        save_edges=False, 
        borders='1111', 
        corners='0000', 
        k_const=12000, 
        minimum_segmentsize=10000, 
        pct_bc=5, 
        sigma=1
    )


def load_tissue_mask(tissue_svs_path,k_const=12000,minimum_segmentsize=10000,dst_shape=None):
    logger.info(f"loading tissue mask for {tissue_svs_path} with k_const:{k_const}...")
    file_type=tissue_svs_path.split('.')[-1].lower()
    tissue_ex_args.svs=tissue_svs_path
    tissue_ex_args.k_const=k_const
    tissue_ex_args.minimum_segmentsize=minimum_segmentsize
    
    if file_type!="qptiff":
        tissue_ex_args.method="graph"
    elif file_type=="qptiff":
        tissue_ex_args.method="otsu"
    
    logger.info(f"tissue_ex_args:{tissue_ex_args}")
    parser_input.check_arguments(tissue_ex_args)
    utility_functions.check_image(tissue_ex_args.svs)

    # Extract tiles
    slide = PySlide(vars(tissue_ex_args))
    tile_extractor = TileGenerator(slide)
    mask,bg=tile_extractor.execute()
    if mask is None:
        logger.error(f"Tissue extraction failed for {tissue_svs_path}!")
        return None
    #clean output dir
    shutil.rmtree(tissue_ex_args.output, ignore_errors=True)

    if file_type!="qptiff":
        bg=[bg[2],bg[1],bg[0]]
        mask = cv2.cvtColor(np.array(mask), cv2.COLOR_RGB2BGR)
        mask[mask==bg]=0
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        mask[mask!=0]=255
        mask=cv2.bitwise_not(mask)
    elif file_type=="qptiff":
        mask=np.array(mask)
        mask=255-mask
    
    re_mask=cv2.resize(mask, (dst_shape[1],dst_shape[0]), interpolation=cv2.INTER_AREA)
    #to bw
    _,re_mask = cv2.threshold(re_mask, np.max(re_mask)/2, 255, cv2.THRESH_BINARY)
    return re_mask

def clean_mask_with_crosses(mask,cross_res):
    mask=mask.copy()
    for c in cross_res:
        mask = cv2.circle(mask, (int(c["center"][0]), int(c["center"][1])), radius=60, color=255, thickness=-1)
    return mask

def remove_small_objects(mask, min_size_p=0.05):
    mask = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    mask = cv2.bitwise_not(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    max_area = max([cv2.contourArea(contour) for contour in contours])
    min_size=max_area*min_size_p
    mask = np.zeros_like(mask)
    for contour in contours:
        if cv2.contourArea(contour) > min_size:
            cv2.drawContours(mask, [contour], -1, 255, -1)
    mask = cv2.bitwise_not(mask)
    return mask

def trim_out_empty_space(mask):
    #this mask is white bg and black tissue
    mask=mask.copy()
    print(f"is mask binary:{is_im_binary(mask)}")
    #top
    top_y=0
    for i in range(mask.shape[0]):
        if np.count_nonzero(mask[i,:])==len(mask[i,:]):
            top_y+=1
        else:
            break
    #bottom
    bottom_y=mask.shape[0]
    for i in range(mask.shape[0]-1,-1,-1):
        if np.count_nonzero(mask[i,:])==len(mask[i,:]):
            bottom_y-=1
        else:
            break
    if top_y>=bottom_y:
        logger.error("top_y>=bottom_y->>no tissue detected in the slide.")
        return None
    #left
    left_x=0
    for i in range(mask.shape[1]):
        if np.count_nonzero(mask[:,i])==len(mask[:,i]):
            left_x+=1
        else:
            break
    #right
    right_x=mask.shape[1]
    for i in range(mask.shape[1]-1,-1,-1):
        if np.count_nonzero(mask[:,i])==len(mask[:,i]):
            right_x-=1
        else:
            break
    print(f"top_y:{top_y} bottom_y:{bottom_y} left_x:{left_x} right_x:{right_x}")
    return mask[top_y:bottom_y,left_x:right_x],[[left_x,top_y],[right_x,bottom_y]]

def trim_out_empty_space_and_devide(mask, n_samples=1):
    # this mask is white bg and black tissue
    mask = mask.copy()
    print(f"is mask binary:{is_im_binary(mask)}")
    
    # left
    left_x = 0
    for i in range(mask.shape[1]):
        if np.count_nonzero(mask[:, i]) == len(mask[:, i]):
            left_x += 1
        else:
            break
    
    # right
    right_x = mask.shape[1]
    for i in range(mask.shape[1] - 1, -1, -1):
        if np.count_nonzero(mask[:, i]) == len(mask[:, i]):
            right_x -= 1
        else:
            break

    if n_samples>1:
        mid_x =left_x+(right_x - left_x) // 2
        
        # print(f"np.count_nonzero(mask[:, mid_x]):{np.count_nonzero(mask[:, mid_x])}")
        # print(f"len(mask[:, mid_x]):{len(mask[:, mid_x])}")
        if np.count_nonzero(mask[:, mid_x]) != len(mask[:, mid_x]):
            logger.error("mid_x is not empty -> seprating tissue at the middle was not successful.")
            return None
        
        # Find the first non-zero column from the middle to the left
        left_mid_x = mid_x
        while left_mid_x > 0 and np.count_nonzero(mask[:, left_mid_x]) == len(mask[:, left_mid_x]):
            left_mid_x -= 1
        
        # Find the first non-zero column from the middle to the right
        right_mid_x = mid_x
        while right_mid_x < mask.shape[1] and np.count_nonzero(mask[:, right_mid_x]) == len(mask[:, right_mid_x]):
            right_mid_x += 1

        masks_r_l_sets=[[left_x,left_mid_x],[right_mid_x,right_x]]
    else:
        masks_r_l_sets=[[left_x,right_x]]

    masks_frame_sets=[]
    for mask_r_l in masks_r_l_sets:
        left=mask_r_l[0]
        right=mask_r_l[1]
        sub_mask=mask[:,left:right].copy()
        # top
        top_y = 0
        for i in range(mask.shape[0]):
            if np.count_nonzero(sub_mask[i, :]) == len(sub_mask[i, :]):
                top_y += 1
            else:
                break
        
        # bottom
        bottom_y = mask.shape[0]
        for i in range(mask.shape[0] - 1, -1, -1):
            if np.count_nonzero(sub_mask[i, :]) == len(sub_mask[i, :]):
                bottom_y -= 1
            else:
                break
        
        if top_y >= bottom_y:
            logger.error("top_y >= bottom_y -> no tissue detected in the slide.")
            return None
        
        masks_frame_sets.append([[left,top_y],[right,bottom_y]])

    masks=[]
    for frame in masks_frame_sets:
        top_y=frame[0][1]
        bottom_y=frame[1][1]
        left_x=frame[0][0]
        right_x=frame[1][0]
        fn=f"top_y: {top_y} bottom_y: {bottom_y} left_x: {left_x} right_x: {right_x}"
        print(fn)
        # fn=fn.replace(":","_")
        # cv2.imwrite(f"res/{fn}.png",mask[top_y:bottom_y, left_x:right_x])

        sub_mask=mask[top_y:bottom_y, left_x:right_x].copy()
        masks.append(sub_mask)
    
    
    return masks, masks_frame_sets
        
def slide_to_scaled_pil_image(slide, target_h=1500):
    large_w, large_h = slide.dimensions
    new_w=round(target_h * large_w / large_h)
    new_h = target_h
    SCALE_FACTOR=large_h/target_h
    level = slide.get_best_level_for_downsample(SCALE_FACTOR)
    whole_slide_image = slide.read_region((0, 0), level, slide.level_dimensions[level])
    whole_slide_image = whole_slide_image.convert("RGB")
    img = whole_slide_image.resize((new_w, new_h), PIL.Image.Resampling.BILINEAR)
    return img, large_w, large_h, new_w, new_h

def tiff_slide_to_scaled_pil_image(slide, target_h=1500):
    l_h, l_w, c = slide.shape
    new_w=round(target_h * l_w / l_h)
    new_h = target_h
    img=cv2.resize(slide, dsize=(new_w, new_h), interpolation=cv2.INTER_CUBIC)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_image=PIL.Image.fromarray(img)
    return pil_image, l_w, l_h, new_w, new_h

def get_reg_image(path,target_h=1500):
    file_type=path.split('.')[-1].lower()
    if file_type!="qptiff":
        slide = openslide.OpenSlide(path)
        return np.array(slide_to_scaled_pil_image(slide, target_h=target_h)[0])
    elif file_type=="qptiff":
        slide = tifffile.imread(path)
        return  np.array(tiff_slide_to_scaled_pil_image(slide, target_h=target_h)[0])

def crop_slide(tslide_p,samples=1,show_plots=False):
    tar_imgs=[]
    restoration_dict={}
    tslide=cv2.imread(tslide_p, 1)
    tar_img = tslide.copy()
    
    ## let cut horizontaly
    def get_t_and_b_y(cross):
        t=cross['true_rec'][1]-cross['true_rec'][3]
        b=cross['true_rec'][1]+2*cross['true_rec'][3]
        return t,b
    res=c_m.get_crosses_extensive(tslide_p)
    top_y,bottom_y=0,tar_img.shape[0]
    
    top_y=max(get_t_and_b_y(res[0])[1],get_t_and_b_y(res[1])[1])
    bottom_y=max(get_t_and_b_y(res[2])[0],get_t_and_b_y(res[3])[0])
    
    tar_img_h=tar_img[top_y:bottom_y,:,:]
    restoration_dict["horizontal_cut"]=[top_y,bottom_y]

    ## lets cut in half if needed
    restoration_dict["smaple_cut"]=samples>1
    restoration_dict["smaple_cut_pos"]=tar_img.shape[1]//2
    if samples>1:
        tar_imgs.append(tar_img_h[:,0:tar_img.shape[1]//2,:])
        tar_imgs.append(tar_img_h[:,tar_img.shape[1]//2:,:])
    else:
        tar_imgs.append(tar_img_h)
    
    return tar_imgs ,restoration_dict

def is_im_binary(im):
    return f"max:{np.max(im)} min:{np.min(im)} unique:{np.unique(im)} shape:{im.shape}"

def match_ai(im1, im2,trims,print_m=print,save_path=None):
    print_m(f"im1 shape:{im1.shape}")
    print_m(f"im2 shape:{im2.shape}")
    #rezise to 250X250 and normalize to 0-1 mack gray scale
    if len(im1.shape)==3:
        im1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
    if len(im2.shape)==3:
        im2 = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY)
    img1 = cv2.resize(im1, (250, 250))
    img2 = cv2.resize(im2, (250, 250))
    _,img1 = cv2.threshold(img1, np.max(img1)/2, 255, cv2.THRESH_BINARY)
    _,img2 = cv2.threshold(img2, np.max(img2)/2, 255, cv2.THRESH_BINARY)
    img1 = img1 / 255.0
    img2 = img2 / 255.0
    # print(f"img1 bin:{is_im_binary(img1)}")
    # print(f"img2 bin:{is_im_binary(img2)}")
    #mini frame
    mini_size=(150,150)
    img_s=(250,250)
    
    
    mini_img2,sx,sy=mini_img(im2,r_size=img_s,mini_size=mini_size)
    mini_img1,sx,sy=mini_img(im1,r_size=img_s,mini_size=mini_size)
    # print(f"mini_img1 bin:{is_im_binary(mini_img1)}")
    # print(f"mini_img2 bin:{is_im_binary(mini_img2)}")
    #expand dims
    img1 = np.expand_dims(img1, axis=-1)
    img2 = np.expand_dims(img2, axis=-1)
    mini_img2=np.expand_dims(mini_img2, axis=-1)
    mini_img1=np.expand_dims(mini_img1, axis=-1)

    #invert
    img1=1-img1
    img2=1-img2
    mini_img2=1-mini_img2
    mini_img1=1-mini_img1
    
    def horz_flip_img(img):
        return img.copy()[:,::-1]
    def spin_180_img(img):
        return np.rot90(img.copy(), 2)
    def horz_flip_p(pts):
        return np.array([pts[1],pts[0],pts[3],pts[2]])
    def spin_180_p(pts):
        return np.array([pts[2],pts[3],pts[0],pts[1]])
    
    def run_ai(img1,img2,mini_img2,pts_src):
        #input
        input = np.concatenate((img1,img2,mini_img2),axis=-1)
        input = np.expand_dims(input, axis=0)
        # print_m(f"input shape:{input.shape}")
        #run AI
        out=model(input)
        # TFSMLayer returns a dict — extract first output
        if isinstance(out, dict):
            out = list(out.values())[0]
        out=out[0]
        out*=150.0
        # print_m(f"out:{out}")
        out_p=np.reshape(out,(-1,2))
        #org out
        mini_dst_out_p=pts_src-out_p
        return mini_dst_out_p
    
    def find_initial_orientation(img1,img2,mini_img2,spin_180=False,horz_flip=False):
        pts_src=np.array([[0,0],[img1.shape[1],0],[img1.shape[1],img1.shape[0]],[0,img1.shape[0]]])
        top_score={"score":0}
        
        #modes to check
        modes=[{"f":lambda x:x,"g":lambda x:x,"mode":"original"}]
        if spin_180:
            modes.append({"f":spin_180_p,'g':spin_180_img,"mode":"spin_180"})
        if horz_flip:
            modes.append({"f":horz_flip_p,'g':horz_flip_img,"mode":"horz_flip"})
        if spin_180 and horz_flip:
            modes.append({"f":lambda x:horz_flip_p(spin_180_p(x)),'g':lambda x:horz_flip_img(spin_180_img(x)),"mode":"spin_180_horz_flip"})
        
        for mode in modes:
            n_s_pts=mode['f'](pts_src)
            n_img1=mode['g'](img1)
            mini_dst_out_p=run_ai(n_img1,img2,mini_img2,pts_src)
            score=run_offset(img1,mini_img2,n_s_pts,mini_dst_out_p,max_u_offset=20,max_i_offset=10,part=2,alpha=50,alpha_step=5,skip_last=True)
            score["mode"]=mode["mode"]
            score["n_pts_src"]=n_s_pts
            score['f']=mode['f']
            score['g']=mode['g']
            print(f"score:{score}")
            top_score=max(top_score,score,key=lambda x: x["score"])
            # if top_score["score"]>0.855:
            #     break

        print(f"top_score:{top_score}")
        return top_score
    
    
    copy_keys=["n_pts_src","f","g"]
    def update_score(score,score_v2):
        for k in copy_keys:
            score_v2[k]=score[k]
        return score_v2

    score=find_initial_orientation(img1,img2,mini_img2,spin_180=True,horz_flip=True)
    max_out_p=np.array([[(p[0]-sx)*img2.shape[1]/mini_size[0],(p[1]-sy)*img2.shape[0]/mini_size[1]] for p in score["dst_pts_o"]])
    # score_v2=run_offset(img1,mini_img2,score["n_pts_src"],score["dst_pts_o"],max_u_offset=10,max_i_offset=8,part=1,alpha=5,alpha_step=1)
    score_v2=run_offset_v2(img1,img2,score["n_pts_src"],max_out_p)
    score=update_score(score,score_v2)
    logger.info(f"final homogrphy score:{score}")

    #remp score convergance
    

    src_b_im=create_thick_border_mask(img1.astype('uint8'))
    _,src_b_im = cv2.threshold(src_b_im, np.max(src_b_im)/2, 255., cv2.THRESH_BINARY)
    img2_borders=create_thick_border_mask(img2.astype('uint8'))
    trg_b_im=mini_img(img2_borders,r_size=img2.shape[:2],mini_size=mini_size,bg=np.zeros)[0]
    _,trg_b_im = cv2.threshold(trg_b_im, np.max(trg_b_im)/2, 255., cv2.THRESH_BINARY)

    src_skeleton, src_skeleton_ord = skeleton(src_b_im)
    trg_skeleton, trg_skeleton_ord = skeleton(trg_b_im)

    max_out_p=np.array([[p[0]*mini_size[0]/img2.shape[1]+sx,p[1]*mini_size[1]/img2.shape[0]+sy] for p in score["dst_pts_o"]])
    pts_src=np.array([[0,0],[img1.shape[1],0],[img1.shape[1],img1.shape[0]],[0,img1.shape[0]]])
    n_pts_src=score['f'](pts_src)

    score_border=run_offset(src_b_im,trg_b_im,n_pts_src,max_out_p,max_u_offset=2,max_i_offset=2,part=0.1,alpha=5,alpha_step=1)
    b_H, _ = cv2.findHomography(n_pts_src, score_border["dst_pts_o"], 0)
    b_H_inv = np.linalg.inv(b_H)
    s_im_out = cv2.warpPerspective(src_skeleton, b_H, (250,250))
    _,s_im_out = cv2.threshold(s_im_out, np.max(s_im_out)/2, 255., cv2.THRESH_BINARY)

    # #save ovelay
    # if save_path is not None:
    #     cv2.imwrite(f"{save_path}_im_out_over.png", np.stack((s_im_out*0, trg_skeleton, s_im_out/255), axis=-1) * 255)
    #     cv2.imwrite(f"{save_path}_im_out_over_trg_skeleton.png", trg_skeleton)
    # s_im_out2=np.zeros_like(s_im_out)
    # for p in trg_skeleton_ord.T:
    #     s_im_out2[p[1],p[0]]=255
    # cv2.imwrite(f"{save_path}_im_out_over2.png", np.stack((s_im_out*0, s_im_out/255, s_im_out2/255), axis=-1) * 255)


    #get overlayed pixels
    overlayed_pixels=[]
    for p in trg_skeleton_ord.T:
        if s_im_out[p[1],p[0]]==255:
                overlayed_pixels.append((p[0],p[1]))
    overlayed_pixels=np.array(overlayed_pixels)
    logger.info(f"overlayed_pixels:{len(overlayed_pixels)}")
    if len(overlayed_pixels)<5:
        logger.error("not enough overlayed pixels")
        return None
    
    overlayed_mask=np.zeros((250,250))
    for p in overlayed_pixels:
        overlayed_mask[p[1],p[0]]=255.

    overlayed_mask_src = cv2.warpPerspective(overlayed_mask, b_H_inv,(250,250))
    _,overlayed_mask_src = cv2.threshold(overlayed_mask_src, np.max(overlayed_mask_src)/2, 255., cv2.THRESH_BINARY)

    overlayed_pixels_r=np.array([np.array([p[0],p[1]]) for p in overlayed_pixels])
    overlayed_pixels_r=np.array([overlayed_pixels_r],dtype=np.float32)
    overlayed_pixels_src=cv2.perspectiveTransform(overlayed_pixels_r, b_H_inv)[0]

    #params
    num_p=len(overlayed_pixels_src)//2#number of points to mark per set
    sets=1
    top_points=16 #number of points to check around each point
    jump=1 #how far is the jump between points(int)

    
    # #params
    # num_p=len(overlayed_pixels_src)//2#number of points to mark per set
    # sets=1
    # top_points=27 #number of points to check around each point
    # jump=1 #how far is the jump between points(int)



    def get_num_points_inds_eqd(points_ord, num_points,starting_point):
        #devide a list of indecies to 4 equal part base on starting point
        num_points_inds = len(points_ord)
        part_size = num_points_inds//num_points
        inds = [starting_point]
        for i in range(1,num_points):
            inds.append((starting_point+i*part_size)%num_points_inds)
        return inds
    
    num_y=len(overlayed_pixels_src)
    starting_points=[i*num_y//sets for i in range(sets)]    
    inds_points=[]
    for stp in starting_points:
        inds=get_num_points_inds_eqd(overlayed_pixels_src, num_p,stp)
        inds_points.append(inds)


    #via geometrics
    def get_closest_points_euclidean(p,points,num_points):
        dists = distance.cdist([p], points, 'euclidean')[0]
        closest_points = nsmallest(num_points, range(len(dists)), key=dists.__getitem__)
        return closest_points

    #via order
    def get_closest_points_order(p,points,num_points,jump=3):
        n=len(points)
        r=num_points//2
        ind=np.argmin(np.linalg.norm(points-p,axis=-1))
        closest_points = list(set([(ind-(i+1)*jump)%n for i in range(r)]+[(ind+(i+1)*jump)%n for i in range(r)]))
        return closest_points

    closest_points_sets=[]
    for i in range(len(inds_points)):
        closest_points_set=[]
        for ind_p in inds_points[i]:
            # closest_points=get_closest_points_order(overlayed_pixels[ind_p],trg_skeleton_ord.T,top_points,jump=jump)
            closest_points=get_closest_points_euclidean(overlayed_pixels[ind_p],trg_skeleton_ord.T,top_points)
            closest_points_set.append(closest_points)
        closest_points_sets.append(closest_points_set)
    

    for cl in closest_points_sets:
        print(f"closest_points:{cl}")

    def dilate_skeleton(skeleton, kernel_size=3, iterations=1):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size,kernel_size))
        dilate = cv2.dilate(skeleton, kernel, iterations=iterations)
        return dilate

    # src_skeleton_dilated = dilate_skeleton(src_skeleton, kernel_size=3, iterations=2)
    # trg_skeleton_dilated = dilate_skeleton(trg_skeleton, kernel_size=3, iterations=1)

    # src_im=np.array(src_skeleton_dilated, dtype=np.uint8)
    # dst_im=np.array(trg_skeleton_dilated, dtype=np.uint8)

    src_im=src_skeleton
    dst_im=trg_skeleton

    global_scores=run_remap_search(src_im,dst_im,overlayed_pixels_src,overlayed_pixels,inds_points,closest_points_sets,trg_skeleton_ord)
    logger.info(f"top global_scores:{global_scores[0]['score']}")
    global_score=global_scores[0]
    global_score['b_H']=b_H

    save_two_step_score(img1,mini_img(img2.astype(np.uint8).squeeze(),r_size=img2.shape[:2],mini_size=mini_size,bg=np.zeros)[0],global_score['src_pts'],global_score['dst_pts'],b_H,grids=(np.mgrid[0:249:250j, 0:249:250j]),save_path=save_path)
    save_two_step_score(src_im/255,dst_im/255,global_score['src_pts'],global_score['dst_pts'],b_H,grids=(np.mgrid[0:249:250j, 0:249:250j]),save_path=save_path+'_border')

    #adjust points to cut
    cut_annot_trim,cut_target_trim=trims
    
    t_dx=cut_target_trim[0][0]
    t_dy=cut_target_trim[0][1]
    max_out_dst_p=np.array([[(p[0]-sx)*img2.shape[1]/mini_size[1],(p[1]-sy)*img2.shape[0]/mini_size[1]] for p in global_score["dst_pts"]])
    max_out_dst_p=np.array([[p[0]*im2.shape[1]/img2.shape[1],p[1]*im2.shape[0]/img2.shape[0]] for p in max_out_dst_p])
    # max_out_dst_p=np.array([[p[0]+t_dx,p[1]+t_dy] for p in max_out_dst_p])    
    global_score["max_out_dst_p"]=max_out_dst_p.copy()
    


    # mid_dst_pts=cv2.perspectiveTransform(np.array([global_score["src_pts"]],dtype=np.float32), global_score["b_H"])[0]
    # max_out_mid_dst_p=np.array([[(p[0]-sx)*img2.shape[1]/mini_size[1],(p[1]-sy)*img2.shape[0]/mini_size[1]] for p in mid_dst_pts])
    # max_out_mid_dst_p=np.array([[p[0]*im2.shape[1]/img2.shape[1],p[1]*im2.shape[0]/img2.shape[0]] for p in max_out_mid_dst_p])
    # max_out_mid_dst_p=np.array([[p[0]+t_dx,p[1]+t_dy] for p in max_out_mid_dst_p])
    # global_score["max_out_mid_dst_p"]=max_out_mid_dst_p

    a_dx=cut_annot_trim[0][0]
    a_dy=cut_annot_trim[0][1]

    max_out_src_p=np.array([[p[0]*im1.shape[1]/img1.shape[1],p[1]*im1.shape[0]/img1.shape[0]] for p in global_score["src_pts"]])
    # max_out_src_p=np.array([[p[0]+a_dx,p[1]+a_dy] for p in max_out_src_p])
    global_score["max_out_src_p"]=max_out_src_p
    

    #base homogrphy max out
    max_out_f_pts_src=np.array([[p[0]*im1.shape[1]/img1.shape[1],p[1]*im1.shape[0]/img1.shape[0]] for p in n_pts_src])
    # max_out_f_pts_src=np.array([[p[0]+a_dx,p[1]+a_dy] for p in max_out_f_pts_src])

    max_out_f_pts_dst=np.array([[(p[0]-sx)*img2.shape[1]/mini_size[1],(p[1]-sy)*img2.shape[0]/mini_size[1]] for p in score_border["dst_pts_o"]])
    max_out_f_pts_dst=np.array([[p[0]*im2.shape[1]/img2.shape[1],p[1]*im2.shape[0]/img2.shape[0]] for p in max_out_f_pts_dst])
    # max_out_f_pts_dst=np.array([[p[0]+t_dx,p[1]+t_dy] for p in max_out_f_pts_dst])

    global_score["max_out_b_H"]= cv2.findHomography(max_out_f_pts_src, max_out_f_pts_dst, 0)[0]

    max_out_f_pts_src=np.array([[p[0]+a_dx,p[1]+a_dy] for p in max_out_f_pts_src])
    max_out_f_pts_dst=np.array([[p[0]+t_dx,p[1]+t_dy] for p in max_out_f_pts_dst])
    global_score["max_out_f_H"]= cv2.findHomography(max_out_f_pts_src, max_out_f_pts_dst, 0)[0]
    # print(f"sx:{sx} sy:{sy}")
    # print(f"t_dx:{t_dx} t_dy:{t_dy}")
    # print(f"a_dx:{a_dx} a_dy:{a_dy}")
    # save_RGB_overlays(img1,img2,mini_img2,mini_size,score,sy,sx,save_path)

    return global_score

def mean_iou(image1, image2):
    # Compute confusion matrix
    #current = np.bincount(image2.ravel() * 2 + image1.ravel(), minlength=4).reshape((2, 2))

    # Compute intersection and union
    #intersection = np.diag(current)
    im1=image1.flatten()
    im2=image2.flatten()
    intersection = np.count_nonzero(np.logical_and(im1,im2))
    union = np.count_nonzero(np.logical_or(im1, im2))

    #print(f"intersection v2:{intersection}")
    #intersection = np.nonzero(np.logical_and(image1.flatten(), image2.flatten()))
    #print(f"intersection v3:{intersection}")
    # union = np.sum(current, axis=1) + np.sum(current, axis=0) - intersection

    # Compute IoU
    IoU = intersection / union

    # Compute mean IoU
    # mean_IoU = np.mean(IoU)

    return IoU

def score_comp(src_im,dst_im,src_pts,dst_pts):
    h_M, _ = cv2.findHomography(src_pts, dst_pts,0)
    im_out = cv2.warpPerspective(src_im, h_M, (dst_im.shape[1],dst_im.shape[0]))
    _,im_out = cv2.threshold(im_out, np.max(im_out)/2, 1., cv2.THRESH_BINARY)
    return mean_iou(im_out,dst_im)

def score_comp_v2(src_im,dst_im,h_M):
    
    im_out = cv2.warpPerspective(src_im, h_M, (dst_im.shape[1],dst_im.shape[0]))
    _,im_out = cv2.threshold(im_out, np.max(im_out)/2, 1., cv2.THRESH_BINARY)
    return mean_iou(im_out,dst_im)

def one_step_score(mid_dst_out,dst_im,mid_dst_rlv_inds,dst_rlv_inds,grids=(np.mgrid[0:249:250j, 0:249:250j])):
    grid_x, grid_y = grids
    
    # Add corner of image
    # corners = np.array([[0, 0], [mid_dst_out.shape[1]-1, 0], [mid_dst_out.shape[1]-1, mid_dst_out.shape[0]-1],[0, mid_dst_out.shape[0]-1]], dtype=np.float32)
    corners = np.array([[0, 0], [0, mid_dst_out.shape[0]], [mid_dst_out.shape[1], 0], [mid_dst_out.shape[1], mid_dst_out.shape[0]]], dtype=np.float32)

    mid_dst_map = np.vstack((mid_dst_rlv_inds, corners))
    dst_map = np.vstack((dst_rlv_inds, corners))

    # Interpolate the map to the grid
    grid_z = griddata(dst_map, mid_dst_map, (grid_x, grid_y), method='cubic')
    map_x = grid_z[:, :, 1].astype('float32')
    map_y = grid_z[:, :, 0].astype('float32')

    out= cv2.remap(mid_dst_out, map_x, map_y,cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    

    return out,mean_iou(out,dst_im)

def plot_one_step_score(mid_dst_im,dst_im,mid_dst_pts,dst_pts,grids=(np.mgrid[0:249:250j, 0:249:250j])):
    mid_dst_im=np.array(mid_dst_im, dtype=np.uint8)
    dst_im=np.array(dst_im, dtype=np.uint8)
    im_out,score=one_step_score(mid_dst_im,dst_im,mid_dst_pts,dst_pts,grids=grids)
    print(f'score:{score}')
    cv2.imwrite("res/im_out.png", im_out * 255)
    cv2.imwrite("res/dst_im.png", dst_im * 255)
    cv2.imwrite("res/graph.png", np.stack((dst_im, im_out,dst_im*0), axis=-1) * 255)

def save_two_step_score(src_im,dst_im,src_pts,dst_pts,M,grids=(np.mgrid[0:249:250j, 0:249:250j]),save_path="res/"):
    print(f'plot_two_step_score params src_im:{src_im.shape} dst_im:{dst_im.shape} src_pts:{src_pts} dst_pts:{dst_pts} M:{M}')
    src_im=np.array(src_im, dtype=np.uint8)
    dst_im=np.array(dst_im, dtype=np.uint8)
    
    mid_dst_pts=cv2.perspectiveTransform(np.array([src_pts],dtype=np.float32), M)[0]
    mid_dst_out=cv2.warpPerspective(src_im, M,(dst_im.shape[1],dst_im.shape[0]))
    _,mid_dst_out = cv2.threshold(mid_dst_out, np.max(mid_dst_out)/2, 1., cv2.THRESH_BINARY)


    im_out,score=one_step_score(mid_dst_out,dst_im,mid_dst_pts,dst_pts,grids=grids)
    _,im_out = cv2.threshold(im_out, np.max(im_out)/2, 1., cv2.THRESH_BINARY)
    print(f"mid_dst_out:{mid_dst_out.shape}")
    print(f"im_out:{im_out.shape}")
    print(f'score:{score}')
    # cv2.imwrite("res/mid_dst_out.png", mid_dst_out * 255)
    # cv2.imwrite("res/im_out.png", im_out * 255)
    # cv2.imwrite("res/mid_graph.png", np.stack((mid_dst_out*0, mid_dst_out,dst_im/255), axis=-1) * 255)
    # cv2.imwrite("res/graph.png", np.stack((dst_im*0, im_out,dst_im/255), axis=-1) * 255)
    # cv2.imwrite("res/graph_overlay.png", np.stack((mid_dst_out*0, im_out,mid_dst_out), axis=-1) * 255)

    cv2.imwrite(f"{save_path}_he.jpg", src_im * 255)
    cv2.imwrite(f"{save_path}_target.jpg", dst_im * 255)
    cv2.imwrite(f"{save_path}_overlay.png", np.stack((dst_im*0, im_out,dst_im), axis=-1) * 255)

def order_points_nn(x,y):
    points=np.c_[x, y]
    clf = NearestNeighbors(n_neighbors=2,radius=1.0).fit(points)
    G = clf.kneighbors_graph()
    T = nx.from_scipy_sparse_array(G)
    # order = list(nx.dfs_preorder_nodes(T, 0))
    paths = [list(nx.dfs_preorder_nodes(T, i)) for i in range(len(points))]
    mindist = np.inf
    minidx = 0

    for i in range(len(points)):
        p = paths[i]           # order of nodes
        ordered = points[p]    # ordered nodes
        # find cost of that order by the sum of euclidean distances between points (i) and (i+1)
        cost = (((ordered[:-1] - ordered[1:])**2).sum(1)).sum()
        if cost < mindist:
            mindist = cost
            minidx = i

    opt_order = paths[minidx]
    # opt_order=order

    xx = x[opt_order]
    yy = y[opt_order]

    return np.stack((xx,yy))

def skeleton(image):
    # Ensure the image is binary
    _, binary_image = cv2.threshold(image, np.max(image)/2, 255, cv2.THRESH_BINARY)
    binary_image = binary_image.astype(np.uint8)
    
    # Apply thinning to get the skeleton
    skeleton = cv2.ximgproc.thinning(binary_image, thinningType=cv2.ximgproc.THINNING_GUOHALL)
    
    # Find connected components in the skeleton
    num_labels, labels_im = cv2.connectedComponents(skeleton)
    
    all_skeleton_curves_ord = []
    
    for label in range(1, num_labels):
        # Extract the current connected component
        component_mask = (labels_im == label).astype(np.uint8) * 255
        skeleton_curve = np.array(np.where(component_mask == 255))
        
        if skeleton_curve.shape[1] > 0:
            # Order the points in the current connected component
            skeleton_curve_ord = order_points_nn(skeleton_curve[1, :], -1 * skeleton_curve[0, :])
            skeleton_curve_ord[1, :] = -1 * skeleton_curve_ord[1, :]
            all_skeleton_curves_ord.append(skeleton_curve_ord)

    unified_curve = np.hstack(all_skeleton_curves_ord)
    return skeleton, unified_curve

def mini_img(img,r_size=(250,250),mini_size=(150,150),bg=np.ones):
    if len(img.shape)==3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mini=img
    mini = cv2.resize(mini, mini_size)
    _,mini = cv2.threshold(mini, np.max(mini)/2, 255, cv2.THRESH_BINARY)
    mini = mini / 255.0
    m2=bg(r_size)
    
    sx=(r_size[0]-mini_size[0])//2
    ex=r_size[0]-sx
    sy=(r_size[1]-mini_size[1])//2
    ey=r_size[1]-sy
    mini=mini.squeeze()
    m2[sy:ey,sx:ex]=mini
    return m2,sx,sy

def run_offset_v2(src_im,dst_im,src_pts,dst_pts,method="trust-constr"):
    src_im=np.array(src_im, dtype=np.uint8)
    dst_im=np.array(dst_im, dtype=np.uint8)
    h_M, _ = cv2.findHomography(src_pts, dst_pts,0)
    res = scipy.optimize.minimize(lambda x:1.0-score_comp_v2(src_im,dst_im,x.reshape((3,3))), h_M.flatten(), method=method)
    # Convert the points to the format expected by cv2.perspectiveTransform()
    points_src = src_pts.reshape(-1, 1, 2).astype(np.float32)

    transformed_points = cv2.perspectiveTransform(points_src, res.x.reshape((3,3)))
    # Convert the result back to your desired format
    transformed_points = transformed_points.reshape(-1, 2)
    score=score_comp_v2(src_im,dst_im,res.x.reshape((3,3)))
    return {"score":score,"dst_pts_o":transformed_points}

def run_offset(src_im,dst_im,src_pts,dst_pts,max_u_offset=10,max_i_offset=6,part=1,alpha=15,alpha_step=1,skip_last=False):
    src_im=np.array(src_im, dtype=np.uint8)
    dst_im=np.array(dst_im, dtype=np.uint8)
    print("run_offset")
    print(f"src_im shape:{src_im.shape}")
    print(f"dst_im shape:{dst_im.shape}")


    
    def rotate_offset_coords_generator(dst_pts, alpha=alpha, step=alpha_step):
        # Calculate center of mass
        center = np.mean(dst_pts, axis=0)
        
        # Convert alpha and step to radians
        alpha_rad = np.deg2rad(alpha)
        step_rad = np.deg2rad(step)
        # Generate angles from -alpha to alpha with step size
        angles = np.arange(-alpha_rad, alpha_rad + step_rad, step_rad)
        for angle in angles:
            # Rotation matrix
            rotation_matrix = np.array([[np.cos(angle), -np.sin(angle)],
                                        [np.sin(angle), np.cos(angle)]])
            # Translate to center, rotate, and translate back
            rotated_points = np.dot(dst_pts - center, rotation_matrix) + center
            yield angle, rotated_points

    def uniform_offset_coords_generator(dst_pts):
        for i in np.arange(-max_u_offset,max_u_offset,part):
            for j in np.arange(-max_u_offset,max_u_offset,part):
                dst_pts_o=dst_pts.copy()
                dst_pts_o[:,0]+=i
                dst_pts_o[:,1]+=j
                yield (i,j),dst_pts_o
    
    def independent_offset_coords_generator(dst_pts,coor_ind):
        for i in np.arange(-max_i_offset,max_i_offset,part):
            for j in np.arange(-max_i_offset,max_i_offset,part):
                dst_pts_o=dst_pts.copy()
                dst_pts_o[coor_ind,0]+=i
                dst_pts_o[coor_ind,1]+=j
                yield (i,j),dst_pts_o

    def pair_offset_coords_generator(dst_pts,coor_ind):
        for i in np.arange(-max_i_offset,max_i_offset,part):
            for j in np.arange(-max_i_offset,max_i_offset,part):
                dst_pts_o=dst_pts.copy()
                dst_pts_o[coor_ind,0]+=i
                dst_pts_o[coor_ind,1]+=j
                second_coor=(coor_ind+1)%4
                dst_pts_o[second_coor,0]+=i
                dst_pts_o[second_coor,1]+=j
                yield (i,j),dst_pts_o
        

    
    max_score={"score":0}
    for off,dst_pts_o in uniform_offset_coords_generator(dst_pts):
        for off_r,dst_pts_o_r in rotate_offset_coords_generator(dst_pts_o):
            score=score_comp(src_im,dst_im,src_pts,dst_pts_o_r)
            score={"score":score,"offset":off,"off_r":off_r,"dst_pts_o":dst_pts_o_r}
            max_score=max(max_score,score,key=lambda x: x["score"])
    best_uniform_score=max_score.copy()
    
    print(f"uniform best score:{best_uniform_score}")

    rounds=16
    for round in range(rounds):
        max_score=best_uniform_score.copy()
        for i in range(4):
            for off,dst_pts_o in independent_offset_coords_generator(best_uniform_score['dst_pts_o'],i):
                score=score_comp(src_im,dst_im,src_pts,dst_pts_o)
                score={"score":score,"offset":off,"dst_pts_o":dst_pts_o}
                max_score=max(max_score,score,key=lambda x: x["score"])
        
        if max_score["score"]==best_uniform_score["score"]:
            print("->no improvement")
            break
        best_uniform_score=max_score.copy()
        print(f"\rRound {round+1} out of {rounds} combinations", end='', flush=True)

    print(f"independent best score:{best_uniform_score}")

    if not skip_last:
        for round in range(rounds):
            max_score=best_uniform_score.copy()
            for i in range(4):
                for off,dst_pts_o in pair_offset_coords_generator(best_uniform_score['dst_pts_o'],i):
                    score=score_comp(src_im,dst_im,src_pts,dst_pts_o)
                    score={"score":score,"offset":off,"dst_pts_o":dst_pts_o}
                    max_score=max(max_score,score,key=lambda x: x["score"])
            
            if max_score["score"]==best_uniform_score["score"]:
                print("->no improvement")
                break
            best_uniform_score=max_score.copy()
            print(f"\rRound {round+1} out of {rounds} combinations", end='', flush=True)

        print(f"pair best score:{best_uniform_score}")


        for round in range(rounds):
            max_score=best_uniform_score.copy()
            for i in range(4):
                for off,dst_pts_o in independent_offset_coords_generator(best_uniform_score['dst_pts_o'],i):
                    score=score_comp(src_im,dst_im,src_pts,dst_pts_o)
                    score={"score":score,"offset":off,"dst_pts_o":dst_pts_o}
                    max_score=max(max_score,score,key=lambda x: x["score"])
            
            if max_score["score"]==best_uniform_score["score"]:
                print("->no improvement")
                break
            best_uniform_score=max_score.copy()
            print(f"\rRound {round+1} out of {rounds} combinations", end='', flush=True)

        print(f"independent2 best score:{best_uniform_score}")
    return best_uniform_score

# def run_search_on_set_m(mid_dst_im, dst_im, search_set, score, base_trg_curve_ord):
#     s = mid_dst_im.shape[0]  # assumes w=h   
#     grids = np.mgrid[0:s-1:s*1j, 0:s-1:s*1j]

#     best_dst = score["dst_pts"].copy()
#     max_score = score['score']

#     def search_point(j):
#         # print(f"searching a point {j+1}/{len(search_set)}")
#         closest_points = search_set[j]
#         local_max_score = max_score
#         local_best_dst = best_dst.copy()
        
#         for c_p in closest_points:
#             n_dst_p = base_trg_curve_ord[:, c_p]
#             n_dst_pts = score["dst_pts"].copy()
#             n_dst_pts[j, :] = n_dst_p
#             _, score_v = one_step_score(mid_dst_im, dst_im, score["mid_dst_pts"], n_dst_pts, grids=grids)
            
#             if score_v > local_max_score:
#                 local_max_score = score_v
#                 local_best_dst = n_dst_pts.copy()
#                 print(f"Thread {j}: max_score: {local_max_score}")

#         return local_best_dst, local_max_score

#     threads = []
#     results = []
#     lock = threading.Lock()

#     def thread_func(j):
#         local_best_dst, local_max_score = search_point(j)
#         with lock:
#             results.append((local_best_dst, local_max_score))

#     for j in range(len(search_set)):
#         t = threading.Thread(target=thread_func, args=(j,))
#         threads.append(t)
#         t.start()

#     for t in threads:
#         t.join()

#     for local_best_dst, local_max_score in results:
#         if local_max_score > max_score:
#             max_score = local_max_score
#             best_dst = local_best_dst.copy()

#     return {'src_pts': score["src_pts"], 'mid_dst_pts': score['mid_dst_pts'], 'dst_pts': best_dst, 'score': max_score}

def run_search_on_set_m2(mid_dst_im, dst_im, search_set, score, base_trg_curve_ord):
    s = dst_im.shape[0]  # assumes w=h   
    grids = np.mgrid[0:s-1:s*1j, 0:s-1:s*1j]

    best_dst = score["dst_pts"].copy()
    max_score = score['score']
    res=[[best_dst, max_score]]
    # Lock for managing access to shared resources (best_dst and max_score)
    lock = threading.Lock()

    def search_point(j,max_score=max_score,best_dst=best_dst):
        closest_points = search_set[j]
        local_max_score = max_score
        local_best_dst = best_dst.copy()
        
        for c_p in closest_points:
            n_dst_p = base_trg_curve_ord[:, c_p].copy()
            n_dst_pts = score["dst_pts"].copy()
            n_dst_pts[j, :] = n_dst_p
            _, score_v = one_step_score(mid_dst_im, dst_im, score["mid_dst_pts"], n_dst_pts, grids=grids)
            
            if score_v > local_max_score:
                local_max_score = score_v
                local_best_dst = n_dst_pts.copy()

        # Lock the shared variables before updating
        if local_max_score > max_score:
            with lock:
                res.append([local_best_dst, local_max_score])
                print(f"Thread {j}: max_score: {local_max_score}")

    # Create and start threads in batches of max 50 threads
    batch_size = 40
    for i in range(0, len(search_set), batch_size):
        threads = []
        for j in range(i, min(i + batch_size, len(search_set))):
            thread = threading.Thread(target=search_point, args=(j,))
            threads.append(thread)
            thread.start()

        # Wait for all threads in the current batch to complete
        for thread in threads:
            thread.join()
    
    top=max(res,key=lambda x: x[1])

    return {'src_pts': score["src_pts"], 'mid_dst_pts': score['mid_dst_pts'], 'dst_pts': top[0], 'score': top[1]}

def run_search_on_set(mid_dst_im,dst_im,search_set,score,base_trg_curve_ord):
    # rlv_p_inds=get_spread_indecies(score['rlv_p_ind'],len(search_set),top=4)
    # plot_score(src_im,dst_im,score["src_pts"][rlv_p_inds],score["dst_pts"][rlv_p_inds])
    s=mid_dst_im.shape[0]#assumes w=h   
    grids = np.mgrid[0:s-1:s*1j, 0:s-1:s*1j]
    
    best_dst=score["dst_pts"].copy()
    max_score=score['score']
    # best_p_j=score['rlv_p_ind']

    for j in range(len(search_set)):
        print(f"searching a point {j+1}/{len(search_set)}")
        # rlv_p_inds=get_spread_indecies(j,len(search_set),top=4)
        closest_points=search_set[j]
        for c_p in closest_points:
            n_dst_p=base_trg_curve_ord[:,c_p]
            n_dst_pts=score["dst_pts"].copy()
            n_dst_pts[j,:]=n_dst_p
            _,score_v=one_step_score(mid_dst_im,dst_im,score["mid_dst_pts"],n_dst_pts,grids=grids)
            
            if score_v>max_score:
                max_score=score_v
                best_dst=n_dst_pts.copy()
                # best_p_j=j
                print(f"max_score:{max_score}")
    return {'src_pts':score["src_pts"], 'mid_dst_pts':score['mid_dst_pts'],'dst_pts':best_dst,'score':max_score}

def run_remap_search(src_im,dst_im,common_src_pts,common_dst_pts,inds_points,closest_points_sets,trg_skeleton_ord):
    #print all params data
    # print(f"src_im shape:{src_im.shape}")
    # print(f"dst_im shape:{dst_im.shape}")
    # print(f"common_src_pts shape:{common_src_pts.shape}")
    # print(f"common_dst_pts shape:{common_dst_pts.shape}")
    # print(f"inds_points shape:{len(inds_points)}")
    # print(f"closest_points_sets shape:{len(closest_points_sets)}")
    # print(f"trg_skeleton_ord shape:{trg_skeleton_ord.shape}")

    src_im=src_im.astype(np.uint8)
    dst_im=dst_im.astype(np.uint8)

    score={
            'src_pts':np.array([common_src_pts[k] for k in inds_points[0]]),
            'dst_pts':np.array([common_dst_pts[k] for k in inds_points[0]]),
            'rlv_p_ind':0,
        }
    h_M, _ = cv2.findHomography(score['src_pts'], score['dst_pts'],0)
    mid_dst_im=cv2.warpPerspective(src_im, h_M, (dst_im.shape[1],dst_im.shape[0]))

    #dial in attempts
    dia=len(closest_points_sets[0])

    #anslate to target
    global_max_score=0
    global_scores=[]
    for i in range(len(inds_points)):
        search_set=closest_points_sets[i]
        print(f"searching a set with {len(search_set)} points, search distance is {len(search_set[0])} with step {search_set[0][1]-search_set[0][0]}")
        score={
            'src_pts':np.array([common_src_pts[k] for k in inds_points[i]]),
            'dst_pts':np.array([common_dst_pts[k] for k in inds_points[i]]),
            'rlv_p_ind':0,
        }
        score['mid_dst_pts']=cv2.perspectiveTransform(np.array([score['src_pts']],dtype=np.float32), h_M)[0]
        _,score['score']=one_step_score(mid_dst_im,dst_im,score['mid_dst_pts'],score['dst_pts'])
        
        init_score=score['score'] 
        logger.info(f"init_score_for_set:{init_score}")
        for k in range(dia):
            logger.info(f"#searching round {k+1}/{dia}")
            t_score=run_search_on_set_m2(mid_dst_im,dst_im,search_set,score,trg_skeleton_ord)
            if t_score['score']>score['score']:
                score=t_score
            else:
                logger.info(f"no improvement")
                break
        

        if score['score']>init_score:
            global_max_score=score['score']
            global_scores.append(score)
            logger.info(f"global_max_score_for_set:{global_max_score}")
        else:
            logger.info(f"no improvement for set")
    if len(global_scores)==0:
        global_scores=[score]

    global_scores.sort(key=lambda x: x['score'],reverse=True)
    return global_scores

def create_thick_border_mask(image, edge_width=2):
    """Creates a mask highlighting all borders with a specified thickness.

    Args:
        image: The grayscale image as a NumPy array.
        edge_width: Thickness of the border in pixels (default 2).

    Returns:
        A mask image where borders are white (2px thick) and the rest is black.
    """

    # Find contours in the closed edges
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Create an empty mask (same size as original image) filled with black
    mask = np.zeros(image.shape[:2], dtype=np.uint8)

    # Draw the contours (thick borders) onto the mask with white pixels
    cv2.drawContours(mask, contours, -1, 255, edge_width)
    
    #add channel
    # mask=np.expand_dims(mask, axis=-1)
    return mask

def save_RGB_overlays(img1,img2,mini_img2,mini_size,score,sy,sx,save_path):
    logger.info(f"Saving all images {save_path}...")
       
    cv2.imwrite(f"{save_path}_he.jpg", cv2.cvtColor(img1.astype('uint8') * 255, cv2.COLOR_GRAY2BGR))


    img1_borders=create_thick_border_mask(img1.astype('uint8'))
    is_im_binary(img1_borders)
    cv2.imwrite(f"{save_path}_he_border.jpg", img1_borders)


    cv2.imwrite(f"{save_path}_target.jpg", mini_img2.astype('uint8') * 255)

    img2_borders=create_thick_border_mask(img2.astype('uint8'))
    mini_img2_borders=mini_img(img2_borders,r_size=img2.shape[:2],mini_size=mini_size,bg=np.zeros)[0]
    is_im_binary(mini_img2_borders)
    cv2.imwrite(f"{save_path}_target_border.jpg", mini_img2_borders * 255)

    max_out_p=np.array([[p[0]*mini_size[0]/img2.shape[1]+sx,p[1]*mini_size[1]/img2.shape[0]+sy] for p in score["dst_pts_o"]])
    h_M_s, _ = cv2.findHomography(score["n_pts_src"], max_out_p, 0)
    im_out = cv2.warpPerspective(img1, h_M_s, (250,250))
    _,im_out = cv2.threshold(im_out, np.max(im_out)/2, 1., cv2.THRESH_BINARY)
    im_out=np.expand_dims(im_out, axis=-1)
    overlay=np.concatenate((img2*0,im_out,mini_img2),axis=-1).astype('uint8') * 255
    logger.info(f"overlay on mini score:{score['score']}")
    cv2.imwrite(f"{save_path}_overlay.jpg", overlay)
    

    score_border=run_offset(img1_borders,mini_img2_borders,score["n_pts_src"],max_out_p,max_u_offset=2,max_i_offset=2,part=0.1,alpha=5,alpha_step=1)
    print(f"score_border:{score_border}")
    print(f"score:{score}")
    h_M_s, _ = cv2.findHomography(score["n_pts_src"], score_border["dst_pts_o"], 0)
    im_out = cv2.warpPerspective(img1_borders, h_M_s, (250,250))
    _,im_out = cv2.threshold(im_out, np.max(im_out)/2, 1., cv2.THRESH_BINARY)
    # score_boarder=score_comp(im_out,mini_img2_borders,score["n_pts_src"],score["dst_pts_o"])
    mini_img2_borders_2=np.expand_dims(mini_img2_borders, axis=-1)
    im_out=np.expand_dims(im_out, axis=-1)
    overlay=np.concatenate((mini_img2_borders_2*0,mini_img2_borders_2,im_out),axis=-1).astype('uint8') * 255
    logger.info(f"overlay on mini borders score:{score_border['score']}")
    cv2.imwrite(f"{save_path}_overlay_border.jpg", overlay)
    # line_search(overlay)

    



    # # max_out_p=np.array([[(p[0]-sx)*img2.shape[1]/mini_size[0],(p[1]-sy)*img2.shape[0]/mini_size[1]] for p in score["dst_pts_o"]])
    # score_v2=run_offset(img1,img2,score["n_pts_src"],max_out_p,max_u_offset=10,max_i_offset=8,part=1,alpha=5,alpha_step=1)
    # score_v2=run_offset(img1,img2,score["n_pts_src"],score_v2["dst_pts_o"],max_u_offset=4,max_i_offset=4,part=0.2,alpha=2,alpha_step=0.5)
    # h_M_r, _ = cv2.findHomography(score["n_pts_src"], score_v2["dst_pts_o"], 0)
    # im_out = cv2.warpPerspective(img1, h_M_r, (250,250))
    # # score_big=score_comp(im_out,img2,score["n_pts_src"],max_out_p)
    # _,im_out = cv2.threshold(im_out, np.max(im_out)/2, 1., cv2.THRESH_BINARY)
    # im_out=np.expand_dims(im_out, axis=-1)
    # overlay=np.concatenate((img2*0,im_out,img2),axis=-1).astype('uint8') * 255
    # logger.info(f"overlay resised score_big:{score_v2['score']}")
    # # plt.scatter(max_out_p[:,0],max_out_p[:,1],c="c")
    # cv2.imwrite(f"{save_path}_overlay_resized.jpg", overlay)

    # #border
    # max_out_p=np.array([[(p[0]-sx)*img2_borders.shape[1]/mini_size[0],(p[1]-sy)*img2_borders.shape[0]/mini_size[1]] for p in score_border["dst_pts_o"]])
    # score_v2=run_offset(img1_borders,img2_borders,score["n_pts_src"],max_out_p,max_u_offset=10,max_i_offset=8,part=1,alpha=5,alpha_step=1)
    # score_v2=run_offset(img1_borders,img2_borders,score["n_pts_src"],score_v2["dst_pts_o"],max_u_offset=4,max_i_offset=4,part=0.2,alpha=2,alpha_step=0.5)
    # h_M_r, _ = cv2.findHomography(score["n_pts_src"], score_v2["dst_pts_o"], 0)
    # im_out = cv2.warpPerspective(img1, h_M_r, (250,250))
    # _,im_out = cv2.threshold(im_out, np.max(im_out)/2, 1., cv2.THRESH_BINARY)
    # score_big_b=score_comp(im_out,img2,score["n_pts_src"],score_v2["dst_pts_o"])
    # im_out=np.expand_dims(im_out, axis=-1)
    # overlay=np.concatenate((img2*0,im_out,img2),axis=-1).astype('uint8') * 255
    # logger.info(f"overlay fsize using new score:{score_big_b:.4f} borders new score:{score_v2['score']:.4f}")
    # cv2.imwrite(f"{save_path}_overlay_resized_border.jpg", overlay)

    #numpy optimize
    def np_m(img1,img2,score,pre=""):
        methods=['Nelder-Mead','Powell','CG','BFGS','Newton-CG','L-BFGS-B','TNC','COBYLA','SLSQP','trust-constr','dogleg','trust-ncg','trust-exact']
        max_out_p=np.array([[p[0]*mini_size[0]/img2.shape[1]+sx,p[1]*mini_size[1]/img2.shape[0]+sy] for p in score["dst_pts_o"]])
        for i,m in enumerate(methods):
            try:
                print(f"method {m} start vector:{max_out_p}")
                score_v2=run_offset_v2(img1,img2,score["n_pts_src"],score["dst_pts_o"],method=m)
                h_M_r, _ = cv2.findHomography(score["n_pts_src"], score_v2["dst_pts_o"], 0)
                im_out = cv2.warpPerspective(img1, h_M_r, (250,250))
                _,im_out = cv2.threshold(im_out, np.max(im_out)/2, 1., cv2.THRESH_BINARY)
                im_out=np.expand_dims(im_out, axis=-1)
                im_out=im_out.astype('uint8')*255
                img2=img2.astype('uint8')*255
                if len(img2.shape)<3:
                    img2=np.expand_dims(img2, axis=-1)
                overlay=np.concatenate((img2*0,im_out,img2),axis=-1)
                cv2.imwrite(f"{save_path}_{pre}_overlay_{m}.jpg", overlay)
            except Exception as e:
                print(f"method {m} failed with {e}")

    # np_m(img1,img2,score,pre="org")
    # np_m(img1_borders,img2_borders,score,pre="boarder")


    #use classic method boarder
    def f_m_sift(img1_borders,img2_borders,pre="sift"):
        MIN_MATCH_COUNT = 10
        sift = cv2.SIFT_create()
        # find the keypoints and descriptors with SIFT
        kp1, des1 = sift.detectAndCompute(img1_borders,None)
        kp2, des2 = sift.detectAndCompute(img2_borders,None)
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 10)
        search_params = dict(checks = 500)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(des1,des2,k=2)
        # store all the good matches as per Lowe's ratio test.
        good = []
        for m,n in matches:
            if m.distance < 0.7*n.distance:
                good.append(m)
        
        if len(good)>MIN_MATCH_COUNT:
            src_pts = np.float32([ kp1[m.queryIdx].pt for m in good ]).reshape(-1,1,2)
            dst_pts = np.float32([ kp2[m.trainIdx].pt for m in good ]).reshape(-1,1,2)
            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,5.0)
            im_out = cv2.warpPerspective(img1, M, (250,250))
            _,im_out = cv2.threshold(im_out, np.max(im_out)/2, 1., cv2.THRESH_BINARY)
            im_out=np.expand_dims(im_out, axis=-1)
            overlay=np.concatenate((img2*0,im_out,img2),axis=-1).astype('uint8') * 255
            matchesMask = mask.ravel().tolist()
            # h,w = img1_borders.shape
            # pts = np.float32([ [0,0],[0,h-1],[w-1,h-1],[w-1,0] ]).reshape(-1,1,2)
            # dst = cv2.perspectiveTransform(pts,M)
            # img2_borders_2 = cv2.polylines(img2_borders,[np.int32(dst)],True,255,3, cv2.LINE_AA)
            cv2.imwrite(f"{save_path}_{pre}_border_match_res.jpg", overlay)
        else:
            print( "Not enough matches are found - {}/{}".format(len(good), MIN_MATCH_COUNT) )
            matchesMask = None

        draw_params = dict(matchColor = (0,255,0),singlePointColor = None,matchesMask = matchesMask,flags = 2)
        img3 = cv2.drawMatches(img1_borders,kp1,img2_borders,kp2,good,None,**draw_params)
        cv2.imwrite(f"{save_path}_{pre}_border_features.jpg", img3)
    
    def explore_match(win, img1, img2, kp1, kp2, good, status = None, H = None):
        # draw homography and lines between matches
        h1, w1 = img1.shape[:2]
        matchesMask = status.ravel().tolist()
        pts = np.float32([[0, 0], [0, h1-1], [w1-1, h1-1], [w1-1, 0]]).reshape(-1,1,2)
        dst = cv2.perspectiveTransform(pts,H)
        

        # img2new = cv2.polylines(img2.copy(), [np.int32(dst)], True,255,3, cv2.LINE_AA)
        draw_params = dict(matchColor = (0,255,0), # draw matches in green color
                        singlePointColor = None,
                        matchesMask = matchesMask, # draw only inliers
                        flags = 2)

        img3 = cv2.drawMatches(img1,kp1,img2,kp2,good,None,**draw_params)
        return img3
    def filter_matches(kp1, kp2, matches, ratio = 0.75):
        # Lows ratio test
        mkp1, mkp2, good= [], [], []
        for m in matches:
            if len(m) == 2 and m[0].distance < m[1].distance * ratio:
                m = m[0]
                mkp1.append( kp1[m.queryIdx] )
                mkp2.append( kp2[m.trainIdx] )
                good.append(m)
        p1 = np.float32([kp.pt for kp in mkp1])
        p2 = np.float32([kp.pt for kp in mkp2])
        kp_pairs = zip(mkp1, mkp2)
        return p1, p2, kp_pairs, good

    def f_m_brisk(img1,img2,pre="brisk"):
        detector = cv2.BRISK_create()
        norm = cv2.NORM_HAMMING
        # finding features
        kp1, desc1 = detector.detectAndCompute(img1, None)
        kp2, desc2 = detector.detectAndCompute(img2, None)
        result1 = cv2.drawKeypoints(img1, kp1, None)
        cv2.imwrite(f"{save_path}_{pre}_features1.jpg", result1)
        result2 = cv2.drawKeypoints(img2, kp2, None)
        cv2.imwrite(f"{save_path}_{pre}_features2.jpg", result2)
        # finding matches
        FLANN_INDEX_LSH    = 6
        flann_params= dict(algorithm = FLANN_INDEX_LSH,
                                    table_number = 6, # 12
                                    key_size = 20,     # 20
                                    multi_probe_level = 2) #2
        matcher = cv2.FlannBasedMatcher(flann_params, {})
        raw_matches = matcher.knnMatch(desc1, trainDescriptors = desc2, k = 2) 
        # finding good matches
        p1, p2, kp_pairs, good = filter_matches(kp1, kp2, raw_matches)
        if len(p1) >= 4:
            src_pts = np.float32([ kp1[m.queryIdx].pt for m in good ]).reshape(-1,1,2)
            dst_pts = np.float32([ kp2[m.trainIdx].pt for m in good ]).reshape(-1,1,2)
            H, status = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            im_out = cv2.warpPerspective(img1, H, (250,250))
            _,im_out = cv2.threshold(im_out, np.max(im_out)/2, 1., cv2.THRESH_BINARY)
            im_out=np.expand_dims(im_out, axis=-1)
            im_out=im_out.astype('uint8')*255
            if len(img2.shape)<3:
                img2=np.expand_dims(img2, axis=-1)
            overlay=np.concatenate((img2*0,im_out,img2),axis=-1)
            cv2.imwrite(f"{save_path}_{pre}_overlay.jpg", overlay)
            print('%d / %d  inliers/matched' % (np.sum(status), len(status)))
        else:
            H, status = None, None
            print('%d matches found, not enough for homography estimation' % len(p1))
        vis = explore_match("win", img1, img2, kp1, kp2, good, status, H)
        cv2.imwrite(f"{save_path}_{pre}_fmatch.jpg", vis)


    def f_m_orb(img1,img2,pre="orb"):
        orb = cv2.ORB_create()
        # find the keypoints with ORB
        kp1, des1 = orb.detectAndCompute(img1,None)
        kp2, des2 = orb.detectAndCompute(img2,None)
        # create BFMatcher object
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        # Match descriptors.
        matches = bf.match(des1,des2)
        # Sort them in the order of their distance.
        matches = sorted(matches, key = lambda x:x.distance)
        print(f"matches:{len(matches)}")
        matches=matches[:100]
        # Draw first 100 matches.
        img3 = cv2.drawMatches(img1,kp1,img2,kp2,matches[:100],None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imwrite(f"{save_path}_{pre}_features.jpg", img3)
        src_pts = np.float32([ kp1[m.queryIdx].pt for m in matches ]).reshape(-1,1,2)
        dst_pts = np.float32([ kp2[m.trainIdx].pt for m in matches ]).reshape(-1,1,2)
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,5.0)
        im_out = cv2.warpPerspective(img1, M, (250,250))
        _,im_out = cv2.threshold(im_out, np.max(im_out)/2, 1., cv2.THRESH_BINARY)
        im_out=np.expand_dims(im_out, axis=-1)
        # im_out=im_out.astype('uint8')*255
        if len(img2.shape)<3:
            img2=np.expand_dims(img2, axis=-1)

        print_image_info(im_out, "im_out")
        print_image_info(img2, "img2")

        overlay=np.concatenate((img2*0,im_out,img2),axis=-1).astype('uint8') * 255
        cv2.imwrite(f"{save_path}_{pre}_overlay.jpg", overlay)

    # f_m_sift(img1_borders,img2_borders,pre="sift_boarder")
    # f_m_sift(img1.astype('uint8')* 255,img2.astype('uint8')* 255,pre="sift")

    
    # f_m_orb(img1_borders,img2_borders,pre="orb_boarder")
    # f_m_orb(img1.astype('uint8')* 255,img2.astype('uint8')* 255,pre="orb")

    # f_m_brisk(img1_borders,img2_borders,pre="brisk_boarder")
    # f_m_brisk(img1.astype('uint8')* 255,img2.astype('uint8')* 255,pre="brisk")

def print_image_info(im_out, image_name):
            print(f"{image_name} type:{im_out.dtype}")
            print(f"{image_name} shape:{im_out.shape}")
            print(f"{image_name} unique:{np.unique(im_out)}")
            print(f"{image_name} max:{np.max(im_out)}")
            print(f"{image_name} min:{np.min(im_out)}")

#grid match
def get_grid(img1,img2,model=model_grid):
    # Use SuperPoint+SuperGlue if available and no keras grid model
    if model is None and sp_sg_matcher is not None:
        logger.info("Using SuperPoint+SuperGlue for grid matching")
        img1_np = np.array(img1)
        img2_np = np.array(img2)
        return sp_sg_matcher.get_grid(img1_np, img2_np)

    img1 = np.array(img1)/ 255.0
    img2 = np.array(img2)/ 255.0

    # # Normalize the images to have similar grey colors
    mean_img1 = np.mean(img1)
    mean_img2 = np.mean(img2)
    std_img1 = np.std(img1)
    std_img2 = np.std(img2)

    img1 = (img1 - mean_img1) / std_img1
    img2 = (img2 - mean_img2) / std_img2

    mean_combined = (mean_img1 + mean_img2) / 2
    std_combined = (std_img1 + std_img2) / 2

    img1 = img1 * std_combined + mean_combined
    img2 = img2 * std_combined + mean_combined

    input_array = np.stack((img1, img2), axis=-1)
    input_array = np.expand_dims(input_array, axis=0)  # Add batch dimension
    # Use the model to predict the 64x64x2 grid for the concatenated images

    prediction = model.predict(input_array)

    # Reshape the prediction to 64x64x2
    prediction = prediction.reshape(64, 64, 2)
    prediction*=16.611172
    prediction+=-0.07410763816

    relevant_shift_x_256 = cv2.resize(prediction[:, :, 0], (256, 256), interpolation=cv2.INTER_LINEAR)
    relevant_shift_y_256 = cv2.resize(prediction[:, :, 1], (256, 256), interpolation=cv2.INTER_LINEAR)
    return relevant_shift_x_256, relevant_shift_y_256

def mix_images_shades(annot_img, trg_img):
    # Match brightness of the images
    mean_annot_img = np.mean(annot_img)
    mean_trg_img = np.mean(trg_img)
    std_annot_img = np.std(annot_img)
    std_trg_img = np.std(trg_img)

    annot_img = (annot_img - mean_annot_img) / std_annot_img
    trg_img = (trg_img - mean_trg_img) / std_trg_img

    mean_combined = (mean_annot_img + mean_trg_img) / 2
    std_combined = (std_annot_img + std_trg_img) / 2

    annot_img = annot_img * std_combined + mean_combined
    trg_img = trg_img * std_combined + mean_combined

    #find color palette for img1 and map img2 colors to that (img2_rev) and vice versa, then average the images with themselves
    img1_palette = np.unique(annot_img)
    img2_palette = np.unique(trg_img)

    img1_rev = np.zeros_like(annot_img)
    img2_rev = np.zeros_like(trg_img)

    for i, color in enumerate(img1_palette):
        img1_rev[annot_img == color] = img2_palette[i % len(img2_palette)]

    for i, color in enumerate(img2_palette):
        img2_rev[trg_img == color] = img1_palette[i % len(img1_palette)]

    annot_img_avg = (annot_img + img1_rev) / 2
    trg_img_avg = (trg_img + img2_rev) / 2
    annot_img=annot_img_avg
    trg_img=trg_img_avg

    return annot_img, trg_img

def stitch(annot_img,trg_img,frame_corners):
    #turn image to greyscale
    if len(annot_img.shape)>2:
        annot_img=cv2.cvtColor(annot_img.copy(), cv2.COLOR_BGR2GRAY)
    if len(trg_img.shape)>2:
        trg_img=cv2.cvtColor(trg_img.copy(), cv2.COLOR_BGR2GRAY)
    
    slices_s=128#size of slices
    slice_s_f=256#size of slices in final imageg for the ai
    jump_x=32#num of pixels to jump in x direction
    jump_y=32#num of pixels to jump in y direction    

    top, bottom, left, right = frame_corners
    
    logger.info(f"Number of slices: {((bottom - top - slices_s) // jump_y) * ((right - left - slices_s) // jump_x)}")

    annot_img, trg_img = mix_images_shades(annot_img, trg_img)

    annot_img_trim = annot_img[top:bottom, left:right]
    trg_img_trim = trg_img[top:bottom, left:right]
    
    #slice the images into slices_s x slices_s slices and jump jump_x and jump_y pixels
    #keep the x and y coordinates of the slices
    x_coords=[]
    y_coords=[]
    grids_shifts=[]
    empty=[]
    for y in range(top, bottom - slices_s, jump_y):
        for x in range(left, right - slices_s, jump_x):
            annot_img_slice = annot_img_trim[y-top:y-top+slices_s, x-left:x-left+slices_s]
            trg_img_slice = trg_img_trim[y-top:y-top+slices_s, x-left:x-left+slices_s]
            #check if the on of the slices is empty
            empty.append(np.mean(annot_img_slice) < 8 or np.mean(trg_img_slice) < 8)
            x_coords.append(x)
            y_coords.append(y)
            if empty[-1]:
                grids_shifts.append(None)
                continue
            
            #resize the slices to slice_s_f x slice_s_f only if needed
            if slices_s != slice_s_f:
                annot_img_slice = cv2.resize(annot_img_slice, (slice_s_f, slice_s_f), interpolation=cv2.INTER_LINEAR)
                trg_img_slice = cv2.resize(trg_img_slice, (slice_s_f, slice_s_f), interpolation=cv2.INTER_LINEAR)
            
            #get the grid for the slice
            grid_shift=get_grid(annot_img_slice,trg_img_slice)
            grid_shift = np.array(grid_shift)
            # print(f"grid_shift shape: {grid_shift.shape}")
            #resize the grid to slices_s x slices_s
            if slices_s != slice_s_f:
                grids_shifts_x = cv2.resize(grid_shift[:, :, 0], (slices_s, slices_s), interpolation=cv2.INTER_LINEAR)
                grids_shifts_y = cv2.resize(grid_shift[:, :, 1], (slices_s, slices_s), interpolation=cv2.INTER_LINEAR)
                grid_shift = np.concatenate((np.expand_dims(grids_shifts_x, axis=2), np.expand_dims(grids_shifts_y, axis=2)), axis=2)
                grid_shift = np.moveaxis(grid_shift, -1, 0)
            # print(f"grid_shift shape: {grid_shift.shape}")
            grids_shifts.append(grid_shift)
    
    #create a grid the size of the image and insert the shifts in the correct positions and average the shifts for each pixel, use 0 shift for the None shifts
    grid_shifts=np.zeros((annot_img.shape[0],annot_img.shape[1],2))
    grid_count=np.zeros((annot_img.shape[0],annot_img.shape[1]))
    for i in range(len(grids_shifts)):
        if grids_shifts[i] is None:
            continue
        x=x_coords[i]
        y=y_coords[i]
        grid_count[y:y+slices_s,x:x+slices_s]+=1    
        grid_shifts[y:y+slices_s,x:x+slices_s,0]+=grids_shifts[i][0,:,:]
        grid_shifts[y:y+slices_s,x:x+slices_s,1]+=grids_shifts[i][1,:,:]
    grid_shifts[:,:,0]/=grid_count
    grid_shifts[:,:,1]/=grid_count
        
    return grid_shifts

def apply_grid_shift(annot_img, frame_corners, grid_shift):
    top, bottom, left, right = frame_corners
    
    annot_img_trim = annot_img[top:bottom, left:right]
    
    # Create the map for cv2.remap
    map_x, map_y = np.meshgrid(np.arange(annot_img_trim.shape[1]), np.arange(annot_img_trim.shape[0]))
    map_x = map_x.astype(np.float32) - grid_shift[top:bottom, left:right, 0]
    map_y = map_y.astype(np.float32) - grid_shift[top:bottom, left:right, 1]
    # Ensure the map coordinates are within the valid range
    map_x = np.clip(map_x, 0, annot_img_trim.shape[1] - 1).astype(np.float32)
    map_y = np.clip(map_y, 0, annot_img_trim.shape[0] - 1).astype(np.float32)
    #add the corners
    map_x[0,0]=0
    map_y[0,0]=0

    # Apply the grid shift using cv2.remap
    shifted_img = cv2.remap(annot_img_trim, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    #plug the shifted image back into the original image
    new_img=np.zeros_like(annot_img)
    new_img[top:bottom, left:right]=shifted_img
    return new_img

if __name__ == "__main__":
    pass