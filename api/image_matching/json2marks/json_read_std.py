################################################################
#################### image_matching (2.0.1) ####################
################################################################

############################################################
#################### json2marks (1.1.1) ####################
############################################################

import os
os.add_dll_directory(f'{os.getcwd()}\\openslide\\openslide-win64-20171122\\bin')
import cv2
import PIL 
import json
import math
import openslide
import numpy as np
import pandas as pd
from tqdm import tqdm
from loguru import logger
from tifffile import tifffile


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

def get_annot_image(path,target_h=1500):
    file_type=path.split('.')[-1].lower()
    if file_type!="qptiff":
        slide = openslide.OpenSlide(path)
        return slide_to_scaled_pil_image(slide, target_h=target_h)
    elif file_type=="qptiff":
        slide = tifffile.imread(path)
        return tiff_slide_to_scaled_pil_image(slide, target_h=target_h)

def path2contour(exterior):
    points=[]
    def add_p(p):
        points.append([p[0],p[1]])

    start=exterior['start']
    path=exterior['path']
    st=(int(start['x']),int(start['y']))
    curr=list(st)
    add_p(st)
    for p in path:
        dp=[int(p['dx']),int(p['dy'])]
        for i in range(len(dp)):
            curr[i]+=dp[i]
        add_p(curr)
    return np.array(points, dtype=np.int32)



def get_exteriors(annotations,indecies):
    exteriors=[]
    ellipses=[]
    for i in indecies:
        areas=annotations[i]['areas']
        for area in areas:
            if "regions" in area:
                regions=area['regions']
            else:
                regions=[]
            
            if "exterior" in regions:
                regions=[regions]
                
            for rg in regions:
                ex=rg['exterior']
                hs=rg['holes']
                exteriors.append([ex,hs])
        
            if "ellipses" in area:
                ellipses=area['ellipses']
            else:
                ellipses=[]
            for el in ellipses:
                ellipses.append(el)              
        
    return exteriors, ellipses

def reshape_contour(cnt,cnt_holes,setting,big_img):
    if setting.action.value=="nothing":
        return [cnt],cnt_holes
    
    (cX,cY), (w, h), angle = cv2.minAreaRect(cnt)
    area=w*h#in pxXpx
    
    holes_area=0
    for hole in cnt_holes:
        _, (hw, hh), _ = cv2.minAreaRect(hole)
        hole_area=hw*hh#in pxXpx
        holes_area+=hole_area
    
    total_area=area-holes_area
    
    if total_area<setting.l_threshold_px:#anyway delete if smaller than lower threshold
            return [],[]

    if total_area<setting.u_threshold_px:
        if setting.action.value=="enlarge":
            r=w/h#relation
            n_h=np.sqrt(setting.u_threshold_px/(r*np.pi))
            n_w=round(r*n_h)
            n_h=round(n_h)
            big_img=cv2.ellipse(big_img, (round(cX),round(cY)), (n_w,n_h),angle, 0, 360, 255, cv2.FILLED)
        return [],[]#if contour in thresholds any way return nothing 
    
    return [cnt],cnt_holes

def reshape_ellipse(axis,setting):
    if setting.action.value=="nothing":
        return axis

    area=axis[0]*axis[1]*np.pi#pxXpx

    if area<setting.l_threshold_px:#anyway delete if smaller than lower threshold
            return None

    if area<setting.u_threshold_px:
        if  setting.action.value=="enlarge":
            r=axis[0]/axis[1]#relation
            n_h=np.sqrt(setting.u_threshold_px/(r*np.pi))
            n_w=round(r*n_h)
            n_h=round(n_h)
            return (n_w,n_h)
        return None#if delete
    return axis

def mark_image(big_image,annotations,layer,setting):
    inds=[i for i,annot in enumerate(annotations) if annot['layer_name']==layer]
    exs,els=get_exteriors(annotations,inds)
    
    #extiriors
    for i in tqdm(range(len(exs))):
        area=exs[i][0]
        holes=exs[i][1]
        cnt=path2contour(area)
        cnt_holes=[]
        for j in range(len(holes)):
                cnt_holes.append(path2contour(holes[j]))
        
        #apply settings
        cnt,cnt_holes=reshape_contour(cnt,cnt_holes,setting,big_image)
        
        if len(cnt)>0:
            big_image=cv2.drawContours(big_image, cnt, -1, color=255, thickness=cv2.FILLED)
            #draw holes
            big_image=cv2.drawContours(big_image, cnt_holes, -1, color=0, thickness=cv2.FILLED)
    
    #ellipses
    for i in tqdm(range(len(els))):
        el=els[i]
        a=round(float(el['a']))
        b=round(float(el['b']))
        cx=round(float(el['center']['x']))
        cy=round(float(el['center']['y']))
        #apply setting to elipses
        new_axis=reshape_ellipse((a,b),setting)
        if new_axis:
            big_image=cv2.ellipse(big_image, (cx,cy), new_axis,0, 0, 360, 255, cv2.FILLED)       

def get_by_layer(annotations,tags,sizes,settings,layers=["Tissue"]):
    scale=settings.scale
    large_w,large_h,new_w, new_h=sizes
    big_image = np.zeros((large_h,large_w,1), np.uint8)
    for layer in layers:
        mark_image(big_image,annotations,layer,settings)
    
    annotation_px=cv2.countNonZero(big_image)
    total_area=annotation_px*(scale**2)#umXum
    logger.info(f"Total annotation area:{total_area}um^2")
    print((new_w, new_h))
    img=cv2.resize(big_image,(new_w, new_h),interpolation=cv2.INTER_AREA)
    
    return img,total_area

def get_areas(json_path):
    with open(json_path) as json_data:
        data = json.load(json_data)
    tags=data["all_tags"]
    annotations=data["annotations"]
    return annotations,tags

def get_size(json_path):
    with open(json_path) as json_data:
        data = json.load(json_data)
    size=data["size"]
    return size