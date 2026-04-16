############################################################
#################### json2marks (1.3.1) ####################
############################################################

import os
if os.name == 'nt':
    os.add_dll_directory(f'{os.getcwd()}\\openslide\\openslide-win64-20171122\\bin')
import cv2
import PIL 
import json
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
    img = whole_slide_image.resize((new_w, new_h), PIL.Image.Resampling.LANCZOS)
    return img, large_w, large_h, new_w, new_h

def tiff_slide_to_scaled_pil_image(slide, target_h=1500):
    l_h, l_w, c = slide.shape
    new_w=round(target_h * l_w / l_h)
    new_h = target_h
    img=cv2.resize(slide, dsize=(new_w, new_h), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_image=PIL.Image.fromarray(img)
    return pil_image, l_w, l_h, new_w, new_h

def get_annot_image(path,target_h=1500):
    file_type=path.split('.')[-1].lower()
    if "tif" not in file_type:
        slide = openslide.OpenSlide(path)
        return slide_to_scaled_pil_image(slide, target_h=target_h)
    else:
        slide = tifffile.imread(path)
        return tiff_slide_to_scaled_pil_image(slide, target_h=target_h)

def mark_image_simple(big_image,areas,compact):
    for i in tqdm(range(len(areas))):
        area=areas[i][0]
        holes=areas[i][1]
        if compact:
            curr=[0,0]
            for i in range(len(area)):
                area[i][0]+=curr[0]
                area[i][1]+=curr[1]
                curr=area[i]
        cnt=[np.array(area, dtype=np.int32)]
        cnt_holes=[]
        for j in range(len(holes)):
            hole=holes[j]
            if compact:
                curr=[0,0]
                for k in range(len(hole)):
                    hole[k][0]+=curr[0]
                    hole[k][1]+=curr[1]
                    curr=hole[k]
            cnt_holes.append(np.array(hole, dtype=np.int32))

        if len(cnt)>0:
            big_image=cv2.drawContours(big_image, cnt, -1, color=255, thickness=cv2.FILLED)
            #draw holes
            big_image=cv2.drawContours(big_image, cnt_holes, -1, color=0, thickness=cv2.FILLED)

    
def get_by_layer(df,tags,sizes,settings,layers=None):
    params=get_parameters(df)
    logger.info(f"Parameters: {params}")
    large_w,large_h,new_w, new_h=sizes
    large_w=params['w']
    large_h=params['h']
    big_image = np.zeros((large_h,large_w,1), np.uint8)
    areas=get_coor_areas(df,layers=layers)
    mark_image_simple(big_image,areas,compact=params['compact'])

    annotation_px=cv2.countNonZero(big_image)
    scale=params['r']
    total_area=annotation_px*(scale**2)#umXum
    logger.info(f"Total annotation area:{total_area}um^2")
    #save full image 
    # cv2.imwrite(f"cv2_annot_full.tiff",big_image)

    img=cv2.resize(big_image,(new_w, new_h),interpolation=cv2.INTER_AREA)
    
    return img,total_area

def get_areas(json_path):
    df = pd.read_json(json_path)
    return df, get_layers_names(df)


def get_coor_areas(df, layers=None):
    rois = df['ROIContainer']['ROIs']
    if layers is not None:
        layer_set = set(layers)
        rois = [r for r in rois if r.get('Id') in layer_set]

    areas = []
    append = areas.append
    for r in rois:
        coords = r.get('ROICoordinate')
        if not coords:
            continue
        holes = r.get('Holes')
        if holes:
            append([coords, holes])
        else:
            append([coords, []])
    return areas

def get_layers_names(df):
    layers=[]
    for roi in df['ROIContainer']['ROIs']:
        layers.append(roi['Id'])
    return layers

def get_parameters(df):
    #get all parameters
    return {
        "w":int(df['fileContainer']['Width']),#px
        "h":int(df['fileContainer']['Height']),#px
        "r":float(df['fileContainer']['MicronPerPixels']),#um/px
        "file_name":df['fileContainer']['FileName'],
        "compact":'Compact' in df['fileContainer']
    }
    
    
def rotate_roi_coordinates(data):
    # Extract image dimensions from fileContainer
    try:
        old_width = int(data["fileContainer"]["Width"])
        old_height = int(data["fileContainer"]["Height"])
    except KeyError:
        logger.error("Error: 'Width' or 'Height' not found in fileContainer can't rotate JSON")
        
    
    # Process each ROI
    rois = data.get("ROIContainer", {}).get("ROIs", [])
    for roi in rois:
        coords = roi.get("ROICoordinate", [])
        new_coords = []
        for point in coords:
            # Each point is assumed to be a list: [x, y]
            x, y = point
            new_point = [y, (old_width - 1) -x]
            new_coords.append(new_point)
        roi["ROICoordinate"] = new_coords

    # Update the fileContainer dimensions: swap width and height
    data["fileContainer"]["Width"] = str(old_height)
    data["fileContainer"]["Height"] = str(old_width)

    return data

def rotate_json(file_path):
    # Read the JSON file
    with open(file_path, "r") as f:
        data = json.load(f)
    
    # Rotate the ROI coordinates
    rotated_data = rotate_roi_coordinates(data)
    base_n=os.path.basename(file_path)

    output_file_path = file_path.replace(base_n,'')+ f"/.extracted/{base_n.split('.')[0]}_rotated.json"
    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    # Write the rotated data to a new file
    with open(output_file_path, "w") as f:
        json.dump(rotated_data, f, indent=2)

    logger.info(f"Rotated ROIs have been saved to {output_file_path}")
    return output_file_path