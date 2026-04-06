################################################################
#################### image_matching (2.0.1) ####################
################################################################

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from loguru import logger
from scipy.interpolate import griddata
import cross_detection.cross_match_sgh as c_m
import json2marks.json_read_his as j_r
import image_matching.slices_match_sgh as s_m

def run_mask_extraction(annot_svs_path, tslide_svs_path,annot_img_shape,tslide_img_shape):
    k_consts=[12000,200]
    minimum_segmentsize=[500,5000]
    min_tissue_precentage=0.002
    annot_tissue_precentage=0
    tslide_tissue_precentage=0

    
    i=0
    while annot_tissue_precentage<min_tissue_precentage and i<len(k_consts):
        annot_mask=s_m.load_tissue_mask(annot_svs_path, k_const=k_consts[i], minimum_segmentsize=minimum_segmentsize[i],dst_shape=annot_img_shape)
        annot_mask=s_m.remove_small_objects(annot_mask)
        annot_tissue_precentage=1-np.count_nonzero(annot_mask)/np.prod(annot_mask.shape)
        logger.info(f"annot_mask:{annot_mask.shape}")
        logger.info(f"annot_tissue_precentage:{annot_tissue_precentage*100}% out of slide.")
        i+=1
    
    j=0
    while tslide_tissue_precentage<min_tissue_precentage and j<len(k_consts):
        tslide_mask=s_m.load_tissue_mask(tslide_svs_path, k_const=k_consts[j], minimum_segmentsize=minimum_segmentsize[j],dst_shape=tslide_img_shape)
        tslide_mask=s_m.remove_small_objects(tslide_mask)
        tslide_tissue_precentage=1-np.count_nonzero(tslide_mask)/np.prod(tslide_mask.shape)
        logger.info(f"tslide_mask:{tslide_mask.shape}")
        logger.info(f"tslide_tissue_precentage:{tslide_tissue_precentage*100}% out of slide.")
        j+=1

    
    
    logger.info(f"annot_tissue_precentage:{annot_tissue_precentage*100}% out of slide.")
    logger.info(f"tslide_tissue_precentage:{tslide_tissue_precentage*100}% out of slide.")
    if abs(annot_tissue_precentage-tslide_tissue_precentage)>0.6:
        logger.warning("tissue precentage is not similar, could not fixed using k_consts. Ignoring.")
    if annot_tissue_precentage<min_tissue_precentage:
        logger.warning("annot_tissue_precentage is too low, could be a very small tissue or failed tissue extraction.->ignoring")
    if tslide_tissue_precentage<min_tissue_precentage:
        logger.warning("tslide_tissue_precentage is too low, could be a very small tissue or failed tissue extraction.->ignoring")
        
    return annot_mask,tslide_mask

def match(
    annot_svs_path,
    tslide_svs_path,
    json_annot_cv2,
    template_setting,
    n_samples=[1,1],
    layers=None,
    save_path=None #include file prefix ../../bstch_111_
):
    logger.info(f"matching {annot_svs_path} -> {tslide_svs_path}")
    logger.info(f"n_samples->annot:{n_samples[0]}, tslide:{n_samples[1]}")
    #load images
    annot_img=s_m.get_reg_image(annot_svs_path)
    logger.info(f"annot_img:{annot_img.shape}")
    tslide_img=s_m.get_reg_image(tslide_svs_path)
    logger.info(f"tslide_img:{tslide_img.shape}")

    
    skip_load_tissue=True
    #load tissues
    annot_mask=None
    tslide_mask=None
    if skip_load_tissue:
        file_a="F:/temp/debugSGHAPI/annot_mask.jpg"
        file_t="F:/temp/debugSGHAPI/tslide_mask.jpg"
        if os.path.isfile(file_a) and os.path.isfile(file_t):
            annot_mask=cv2.imread(file_a,0)
            tslide_mask=cv2.imread(file_t,0)
            print(f"loaded masks from {file_a} and {file_t}")
    
    if annot_mask is None or tslide_mask is None:
        annot_mask,tslide_mask=run_mask_extraction(annot_svs_path, tslide_svs_path,annot_img.shape,tslide_img.shape)

        if skip_load_tissue:
            cv2.imwrite(file_a, annot_mask)
            cv2.imwrite(file_t, tslide_mask)
            print(f"saved masks to {file_a} and {file_t}")        
    
    logger.info(f"annot_mask:{annot_mask.shape}")
    logger.info(f"tslide_mask:{tslide_mask.shape}")
    #save tissue samples masks
    if save_path is not None:
        os.makedirs('/'.join(save_path.split('/')[:-1])+'/', exist_ok=True)
        cv2.imwrite(save_path+'annot_mask.png', annot_mask)
        cv2.imwrite(save_path+'tslide_mask.png', tslide_mask)

    #get annotation image
    source=json_annot_cv2
    
    #try and get crosses on the annotation slide
    cross_res_annot=c_m.get_crosses_extensive(annot_img)
    if cross_res_annot is not None:
        logger.info("found the fiducials structure in the annotation slide image!")
    else:
        logger.info("did not find fiducials structures in the annotation slide image! Ignored (OK)")
    
    #try and get crosses on the tslide
    cross_res=c_m.get_crosses_extensive(tslide_img)
    if cross_res is not None:
        logger.info("found the fiducials structure in the target slide image!")
    else:
        logger.warning("did not find the fiducials structure in the target slide image! Proceeding without crosses...")

    tslide_scale=None
    if cross_res is not None:
        tslide_scale=c_m.get_scale(cross_res)
        logger.info(f"tslide_scale:{tslide_scale} px/um")
        logger.info(f"tslide_scale:{tslide_scale**2} (px/um)^2")
    else:
        tslide_scale = tslide_img.shape[1] / 43566.0
        logger.warning(f"estimated tslide_scale:{tslide_scale} px/um (from image width)")

    #use crosses to clean masks
    if cross_res_annot is not None:
        annot_mask=s_m.clean_mask_with_crosses(annot_mask,cross_res_annot)
    if cross_res is not None:
        tslide_mask=s_m.clean_mask_with_crosses(tslide_mask,cross_res)

    #save cleaned masks
    if save_path is not None:
        cv2.imwrite(save_path+'annot_mask_cleaned.png', annot_mask)
        cv2.imwrite(save_path+'tslide_mask_cleaned.png', tslide_mask)
    
    #cutouts
    annot_trim,annot_frame=s_m.trim_out_empty_space_and_devide(annot_mask,n_samples[0])
    for ann_trm in annot_trim:
        print(f"annot_trim:{ann_trm.shape}")
    tslide_trim,tslide_frame=s_m.trim_out_empty_space_and_devide(tslide_mask,n_samples[1])
    for tsl_trm in tslide_trim:
        print(f"tslide_trim:{tsl_trm.shape}")
    #save trims
    if save_path is not None:
        for i in range(n_samples[0]):
            cv2.imwrite(save_path+f"annot_trim_{i+1}_outof_{n_samples[0]}.png", annot_trim[i])
        for i in range(n_samples[1]):
            cv2.imwrite(save_path+f"tslide_trim_{i+1}_outof_{n_samples[1]}.png", tslide_trim[i])
    
    

    #match each croped part of the tslide
    if n_samples[0]==1 and n_samples[1]==1:
        match_res, score,annot_coverage,px_annot_targ=match_trims(annot_trim[0],annot_frame[0], tslide_trim[0],tslide_frame[0], annot_img, tslide_img, annot_mask, tslide_mask, source, save_path=save_path,sample_num=[1,1])
    else:
        if n_samples[0]==1 and n_samples[1]==2:
            match_res1, score1,annot_coverage1,px_annot_targ1=match_trims(annot_trim[0],annot_frame[0], tslide_trim[0],tslide_frame[0], annot_img, tslide_img, annot_mask, tslide_mask, source, save_path=save_path,sample_num=[1,1])
            match_res2, score2,annot_coverage2,px_annot_targ2=match_trims(annot_trim[0],annot_frame[0], tslide_trim[1],tslide_frame[1], annot_img, tslide_img, annot_mask, tslide_mask, source, save_path=save_path,sample_num=[1,2])
        elif n_samples[0]==2 and n_samples[1]==2:
            match_res1, score1,annot_coverage1,px_annot_targ1=match_trims(annot_trim[0],annot_frame[0], tslide_trim[0],tslide_frame[0], annot_img, tslide_img, annot_mask, tslide_mask, source, save_path=save_path,sample_num=[1,1])
            match_res2, score2,annot_coverage2,px_annot_targ2=match_trims(annot_trim[1],annot_frame[1], tslide_trim[1],tslide_frame[1], annot_img, tslide_img, annot_mask, tslide_mask, source, save_path=save_path,sample_num=[2,2])
        else:
            logger.error(f"n_samples:{n_samples} not supported!")
            return None
        
        match_res={"target_shape":match_res1["target_shape"],"res":match_res1["res"]+match_res2["res"],"annot_coverage":(annot_coverage1+annot_coverage2)/2}
        score=(score1["score"]+score2["score"])/2
        annot_coverage=(annot_coverage1+annot_coverage2)/2
        px_annot_targ=(px_annot_targ1+px_annot_targ2)/2
            
    if match_res is None:
        logger.error("was not able to match the annotation slice to any of the slices in the target slide!")
        return None
    
    logger.info(f"matched the annotation slice to 1/1 slices in the target slide!")
    logger.info(f"px_annot_targ:{px_annot_targ}")
    um2_annot_targ=px_annot_targ*tslide_scale**-2
    logger.info(f"tslide_annot_area:{um2_annot_targ} um^2")
    #recunstruct tslide with annotations
    if len(match_res["res"].shape)==2:
        rec_tslide=cv2.cvtColor(match_res["res"], cv2.COLOR_GRAY2BGR)
    else:
        rec_tslide=match_res["res"]


    #match the tslide to the print format
    template_layer_img = cv2.imread(template_setting["template_layer_path"], 1)
    template_cross_img = cv2.imread(template_setting["template_cross_path"], 1)

    if cross_res is not None:
        #slide crosses are ordered ->top left, top right, bottom left, bottom right
        #to match the template the template crosses should be in this order-> top right, bottom right, top left, bottom left
        template_cross_centers=[
            template_setting["top_right"],
            template_setting["bottom_right"],
            template_setting["top_left"],
            template_setting["bottom_left"]
        ]
        tslide_h_print, _ = cv2.findHomography(np.array([tuple(c["center"]) for c in cross_res]), np.array(template_cross_centers), cv2.RANSAC)
        # tslide_to_print
        final= cv2.warpPerspective(rec_tslide, tslide_h_print, (template_layer_img.shape[1],template_layer_img.shape[0]))
    else:
        # No crosses — use corner-based homography to fit image into template area
        logger.warning("No crosses for template mapping — using corner-based fit")
        h, w = rec_tslide.shape[:2]
        src_corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        dst_corners = np.array([
            template_setting["top_right"],
            template_setting["bottom_right"],
            template_setting["top_left"],
            template_setting["bottom_left"]
        ], dtype=np.float32)
        tslide_h_print, _ = cv2.findHomography(src_corners, dst_corners, cv2.RANSAC)
        final= cv2.warpPerspective(rec_tslide, tslide_h_print, (template_layer_img.shape[1],template_layer_img.shape[0]))
    
    #masks
    white_mask_annot=cv2.inRange(final, (254, 254, 254), (255, 255, 255))
    black_mask_template1=cv2.inRange(template_layer_img,(0,0,0),(1,1,1))
    black_mask_template2=cv2.inRange(template_cross_img,(0,0,0),(1,1,1))
    
    overlay1=template_layer_img.copy()
    overlay1[np.where(white_mask_annot & black_mask_template1)]=255

    overlay2=overlay1.copy()
    overlay2[np.where(black_mask_template2)]=0

    
    #check img
    background = tslide_img.copy()
    if cross_res is not None:
        for c in cross_res:
            background = cv2.circle(background, (int(c["center_true_rec"][0]), int(c["center_true_rec"][1])), radius=1, color=(255, 0, 0), thickness=-1)
    background=cv2.warpPerspective(background, tslide_h_print, (template_layer_img.shape[1],template_layer_img.shape[0]))
    added_image = cv2.addWeighted(background,0.4,overlay2,0.1,0)
    
    return overlay2, added_image, score ,annot_coverage, um2_annot_targ


def match_trims(annot_trim,annot_frame, tslide_trim,tslide_frame, annot_img, tslide_img, annot_mask, tslide_mask, source, save_path=None,sample_num=[1,1]):
    """
    Match each cropped part of the tslide and return the results.

    Parameters:
    - annot_trim: Trimmed annotation image parts.
    - tslide_trim: Trimmed target slide image parts.
    - annot_img: Original annotation image.
    - tslide_img: Original target slide image.
    - annot_mask: Annotation mask.
    - tslide_mask: Target slide mask.
    - source: Source image for perspective transformation.
    - save_path: Path to save the results (optional).

    Returns:
    - match_res: Dictionary containing target shape, result image, and annotation coverage.
    """
    logger.info(f"matching sample number {sample_num[0]} -> {sample_num[1]}")
    prefix = f"sample_{sample_num[0]}_{sample_num[1]}_"

    def one_image_outside_box(img, frame):
        mask = np.ones_like(img)*np.max(img)
        top_y=frame[0][1]
        bottom_y=frame[1][1]
        left_x=frame[0][0]
        right_x=frame[1][0]
        mask[top_y:bottom_y, left_x:right_x] = img[top_y:bottom_y, left_x:right_x]
        return mask
    def zero_image_outside_box(img, frame):
        mask = np.zeros_like(img)
        top_y=frame[0][1]
        bottom_y=frame[1][1]
        left_x=frame[0][0]
        right_x=frame[1][0]
        mask[top_y:bottom_y, left_x:right_x] = img[top_y:bottom_y, left_x:right_x]
        return mask
    #make sure masks are zero outside the box
    annot_mask=one_image_outside_box(annot_mask,annot_frame)
    tslide_mask=one_image_outside_box(tslide_mask,tslide_frame)
    source=zero_image_outside_box(source,annot_frame)
    annot_img_msk=annot_img*np.logical_not(np.expand_dims(annot_mask, axis=-1))
    tslide_img_msk=tslide_img*np.logical_not(np.expand_dims(tslide_mask, axis=-1))
    
    #save masks
    def save_image(image,image_name, n=""):
        if save_path is not None:
            os.makedirs('/'.join(save_path.split('/')[:-1]) + '/', exist_ok=True)
            prefix = f"sample_{sample_num[0]}_{sample_num[1]}_"
            logger.info(f"saving: {save_path + prefix + f'{n}{image_name}.png'}")
            cv2.imwrite(save_path + prefix + f'{n}{image_name}.png', image)
    
    if save_path is not None:
        os.makedirs('/'.join(save_path.split('/')[:-1])+'/', exist_ok=True)
        cv2.imwrite(save_path+f"annot_mask_{sample_num[0]}_outof_{sample_num[1]}.png", annot_mask)
        cv2.imwrite(save_path+f"tslide_mask_{sample_num[0]}_outof_{sample_num[1]}.png", tslide_mask)
        cv2.imwrite(save_path+f"source_{sample_num[0]}_outof_{sample_num[1]}.png", source)
        cv2.imwrite(save_path+f"source_masked_{sample_num[0]}_outof_{sample_num[1]}.png", annot_img_msk)
        cv2.imwrite(save_path+f"tslide_img_masked_{sample_num[0]}_outof_{sample_num[1]}.png", tslide_img_msk)
        
    
    match_res = None
    
    save_for_debug=False
    score=None
    if save_for_debug:
        file=f"F:/temp/debugSGHAPI/data_{prefix}.npy"
        #check if ifle exist
        if os.path.isfile(file):
            #load data
            score=np.load(file, allow_pickle=True)
            print(f"loaded score from {file}")  
            print(f"score keys:{score}")      
    if score is None:
        score=s_m.match_ai(annot_trim, tslide_trim,trims=[annot_frame,tslide_frame],save_path=save_path+f"{sample_num[0]}_outof_{sample_num[1]}")
        if score is None:
            logger.error(f"failed to match the annotation slice {sample_num[0]} to the target slide {sample_num[1]} slice!")
            return None
        #save score
        if save_for_debug:
            np.save(file, score)
            print(f"saved score to {file}")
    
    top_left = tslide_frame[0]
    trimmed_size = tslide_trim.shape[:2]

    if len(score['max_out_dst_p']) > 0:
        b_H = score['b_H']
        max_out_b_H = score['max_out_b_H']
        max_out_f_H = score['max_out_f_H']
        mid_dst_p = cv2.perspectiveTransform(np.array([score['src_pts']], dtype=np.float32), b_H)[0]

        mid_dst_out = cv2.warpPerspective(source, max_out_f_H, (tslide_img.shape[1], tslide_img.shape[0]))
        _, mid_dst_out = cv2.threshold(mid_dst_out, np.max(mid_dst_out) / 2, 255., cv2.THRESH_BINARY)
        save_image(mid_dst_out,"mid_dst_out", n="")
        
        def process_annot_image(annot_img, tslide_img=tslide_img, max_out_f_H=max_out_f_H,dst_pts=score['dst_pts'],save_path=save_path,n="_pai_"):
            mid_dst_w_annot_out = cv2.warpPerspective(annot_img, max_out_f_H, (tslide_img.shape[1], tslide_img.shape[0]))
            w_annot_img = mid_dst_w_annot_out.copy()
            w_annot_img[top_left[1]:top_left[1] + trimmed_size[0], top_left[0]:top_left[0] + trimmed_size[1]] = one_step_score4(
                mid_dst_w_annot_out[top_left[1]:top_left[1] + trimmed_size[0], top_left[0]:top_left[0] + trimmed_size[1]], mid_dst_p, dst_pts, prefix=save_path + f"{sample_num[0]}_outof_{sample_num[1]}_mid_dst_{n}_w_annot_out_")
            
            save_image(w_annot_img, '_pai_', n=n)
            return w_annot_img
        
        w_annot_img_msk = process_annot_image(annot_img_msk, n="w_annot_img_msk")

        #run grid match
        frame_pad = trimmed_size[0]//5  # Example padding

        top = max(top_left[1] - frame_pad, 0)
        bottom = min(top_left[1] + trimmed_size[0] + frame_pad, annot_img.shape[0])
        left = max(top_left[0] - frame_pad, 0)
        right = min(top_left[0] + trimmed_size[1] + frame_pad, annot_img.shape[1])
        frame_corners=[top,bottom,left,right]
        
        grid_shift=s_m.stitch(w_annot_img_msk, tslide_img_msk, frame_corners)
        

        def process_annot_image_also_grid(annot_img, trg_img, frame_corners, grid_shift,H=max_out_f_H,dst_pts=score['dst_pts'],save_path=save_path,n="_p_"):
            w_annot_img = process_annot_image(annot_img, trg_img, H,dst_pts, save_path, n="_pai_"+n)
            w_annot_img = s_m.apply_grid_shift(w_annot_img, frame_corners, grid_shift)
            save_image(w_annot_img, '_paiag_', n=n)
            return w_annot_img

        #the res
        overlaid_target = np.zeros(tslide_img.shape[:2], dtype=np.uint8)
        overlaid_target[top_left[1]:top_left[1] + trimmed_size[0], top_left[0]:top_left[0] + trimmed_size[1]] = one_step_score4(
            mid_dst_out[top_left[1]:top_left[1] + trimmed_size[0], top_left[0]:top_left[0] + trimmed_size[1]], mid_dst_p, score['dst_pts'],prefix=save_path + f"{sample_num[0]}_outof_{sample_num[1]}_mid_dst_out_")
        save_image(overlaid_target,'overlaid_target_pregrid', n="")
        overlaid_target = s_m.apply_grid_shift(overlaid_target, frame_corners, grid_shift)
        save_image(overlaid_target,'overlaid_target', n="")

        # #save overlaid_target
        # if save_path is not None:
        #     os.makedirs('/'.join(save_path.split('/')[:-1]) + '/', exist_ok=True)
        #     logger.info(f"saving: {save_path + prefix + 'overlaid_target.png'}")
        #     cv2.imwrite(save_path + prefix + 'overlaid_target.png', overlaid_target)
        
        #calculate total annotations area
        nonzeros_px_annot_targ = np.count_nonzero(overlaid_target)
        

        w_annot_img = process_annot_image(annot_img, n="w_annot_img")
        
        w_annot_mask = process_annot_image_also_grid(255 - annot_mask, tslide_img, frame_corners, grid_shift, H=max_out_f_H, dst_pts=score['dst_pts'], n="w_annot_mask")

        # mid_dst_w_annot_mask_out = cv2.warpPerspective(255 - annot_mask, max_out_f_H, (tslide_img.shape[1], tslide_img.shape[0]))
        # w_annot_mask = mid_dst_w_annot_mask_out.copy()
        # w_annot_mask[top_left[1]:top_left[1] + trimmed_size[0], top_left[0]:top_left[0] + trimmed_size[1]] = one_step_score4(
        #     mid_dst_w_annot_mask_out[top_left[1]:top_left[1] + trimmed_size[0], top_left[0]:top_left[0] + trimmed_size[1]], mid_dst_p, score['dst_pts'])
        # w_annot_mask = np.expand_dims(w_annot_mask, axis=-1).astype('uint8')
        # #save w_annot_mask
        # if save_path is not None:
        #     os.makedirs('/'.join(save_path.split('/')[:-1]) + '/', exist_ok=True)
        #     logger.info(f"saving: {save_path + prefix + 'w_annot_mask.png'}")
        #     cv2.imwrite(save_path + prefix + 'w_annot_mask.png', w_annot_mask)
        
        w_tslide_mask = 255 - np.expand_dims(tslide_mask, axis=-1).astype('uint8')

        logger.info(f"w_tslide_mask: {np.min(w_tslide_mask)}, {np.max(w_tslide_mask)}")
        logger.info(f"w_annot_img: {np.min(w_annot_img)}, {np.max(w_annot_img)}")
        logger.info(f"w_annot_shape: {w_annot_img.shape}")
        logger.info(f"w_tslide_shape: {w_tslide_mask.shape}")
        logger.info(f"tslide_img_shape: {tslide_img.shape}")
        logger.info(f"sample number {sample_num[0]} -> {sample_num[1]}")

        overlaid_tissues = cv2.addWeighted(tslide_img.astype(np.float32), 0.5, w_annot_img.astype(np.float32), 0.5, 0)
        #save overlaid_tissues
        if save_path is not None:
            os.makedirs('/'.join(save_path.split('/')[:-1]) + '/', exist_ok=True)
            logger.info(f"saving: {save_path + prefix + 'overlaid_tissues.png'}")
            cv2.imwrite(save_path + prefix + 'overlaid_tissues.png', overlaid_tissues)
        im1 = overlaid_target.flatten()
        im2 = tslide_mask.flatten()
        annot_coverage = np.count_nonzero(np.logical_and(im1, im2)) / np.count_nonzero(im1)

        if save_path is not None:
            os.makedirs('/'.join(save_path.split('/')[:-1]) + '/', exist_ok=True)
            logger.info(f"saving: {save_path + prefix + 'overlaid_annotations.png'}")
            cv2.imwrite(save_path + prefix + 'overlaid_annotations.png', cv2.addWeighted(tslide_img.astype(np.float32), 0.5, cv2.cvtColor(overlaid_target.astype(np.float32), cv2.COLOR_GRAY2BGR), 0.5, 0))

            if annot_img.shape[:2] == source.shape[:2]:
                logger.info(f"saving: {save_path + prefix + 'overlaid_annotations_h_e.png'}")
                cv2.imwrite(save_path + prefix + 'overlaid_annotations_h_e.png', cv2.addWeighted(annot_img.astype(np.float32), 0.5, cv2.cvtColor(source.astype(np.float32), cv2.COLOR_GRAY2BGR), 0.5, 0))

        match_res = {"target_shape": tslide_img.shape, "res": overlaid_target, "annot_coverage": annot_coverage}

    return match_res,score,annot_coverage,nonzeros_px_annot_targ



def one_step_score4(mid_dst_out,mid_dst_org_pts,dst_org_pts,prefix=""):
    cx=mid_dst_out.shape[1]
    cy=mid_dst_out.shape[0]
    corners = np.array([[0, 0], [0, cx], [cy, 0], [cy, cx]], dtype=np.float32)
    mid_dst_org_pts = np.vstack((mid_dst_org_pts.copy(), corners))
    dst_org_pts = np.vstack((dst_org_pts.copy(), corners))
    H, _ = cv2.findHomography(dst_org_pts, mid_dst_org_pts, cv2.RANSAC)
    out = cv2.warpPerspective(mid_dst_out, H, (mid_dst_out.shape[1], mid_dst_out.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    #save
    cv2.imwrite(f"{prefix}+out.png", out)
    return out
