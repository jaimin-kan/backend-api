############################################################
#################### json2marks (1.3.1) ####################
############################################################

import os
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

def mark_image_simple(big_image,areas):
    for i in tqdm(range(len(areas))):
        area=areas[i][0]
        cnt=[np.array(area, dtype=np.int32)]
        
        holes=areas[i][1]
        cnt_holes=[]
        for j in range(len(holes)):
            hole=holes[j]
            cnt_holes.append(np.array(hole, dtype=np.int32))

        if len(cnt)>0:
            big_image=cv2.drawContours(big_image, cnt, -1, color=255, thickness=cv2.FILLED)
            #draw holes
            big_image=cv2.drawContours(big_image, cnt_holes, -1, color=0, thickness=cv2.FILLED)

def pair_holes_to_areas(areas, compact=False):
    """
    Input:  areas = [[outer_coords or [], [hole_coords, ...]], ...]
            - get_coor_areas() can emit rows where outer == [] and holes has one ring (standalone hole).
    Output: [[outer_coords, [hole_coords, ...]], ...]  (only true outers returned)
    Logs:
      - counts of inputs
      - timing
      - pairing stats (#paired, #orphans)
      - periodic progress (every 500 holes) and first 10 holes (to see examples without spam)
    """
    import time
    import numpy as np, cv2

    t0 = time.perf_counter()

    def as_cnt(coords, dtype=np.float32, compact=compact):
        if compact:
            curr=[0,0]
            for i in range(len(coords)):
                coords[i][0]+=curr[0]
                coords[i][1]+=curr[1]
                curr=coords[i]
        a = np.asarray(coords, dtype=dtype)
        return a.reshape(-1, 1, 2)

    def rect_contains(r_out, r_in):
        x, y, w, h = r_out; X, Y, W, H = r_in
        return (x <= X) and (y <= Y) and (x + w >= X + W) and (y + h >= Y + H)

    # --- collect outers and holes -------------------------------------------------
    outers = []      # dicts: {i, coords, cnt, bbox, area}
    hole_list = []   # dicts: {coords, cnt, bbox}

    for i, (outer_coords, holes_here) in enumerate(areas):
        if outer_coords:  # true outer perimeter
            cnt_f32  = as_cnt(outer_coords, np.float32)
            bbox_i32 = cv2.boundingRect(cnt_f32.astype(np.int32))
            area_abs = float(abs(cv2.contourArea(cnt_f32)))
            outers.append({"i": i, "coords": outer_coords, "cnt": cnt_f32,
                           "bbox": bbox_i32, "area": area_abs})
        # collect any holes listed in this row (standalone holes appear this way)
        for hcoords in holes_here:
            if hcoords:
                hcnt_f32 = as_cnt(hcoords, np.float32)
                hb_i32   = cv2.boundingRect(hcnt_f32.astype(np.int32))
                hole_list.append({"coords": hcoords, "cnt": hcnt_f32, "bbox": hb_i32})

    logger.info(f"[pair_holes_to_areas] collected {len(outers)} outers and {len(hole_list)} holes")

    if not outers:
        logger.info("[pair_holes_to_areas] no outers found; returning empty list")
        return []
    if not hole_list:
        logger.info("[pair_holes_to_areas] no holes found; returning outers unchanged")
        return [[o["coords"], []] for o in outers]

    # sort outers by area ascending => first containment match is the immediate parent
    outers_sorted = sorted(outers, key=lambda d: d["area"])
    mapping = {o["i"]: [] for o in outers_sorted}

    # stats
    paired = 0
    orphans = 0
    total_bbox_candidates = 0
    total_poly_tests = 0

    # per-hole logging throttle
    LOG_FIRST_N = 10
    LOG_EVERY_N = 500

    # --- assign each hole to its smallest containing outer ------------------------
    for hidx, h in enumerate(hole_list):
        hb = h["bbox"]
        hv = h["cnt"].reshape(-1, 2)
        # pick two well-spaced vertices; change to centroid-first if you prefer
        test_pts = [
            (float(hv[0, 0]), float(hv[0, 1])),
            (float(hv[len(hv)//2, 0]), float(hv[len(hv)//2, 1])),
        ]

        bbox_candidates = 0
        poly_tests = 0
        parent = None

        for o in outers_sorted:
            if not rect_contains(o["bbox"], hb):
                continue
            bbox_candidates += 1
            # strictly inside (>0). Use >=0 if touching edges should count as inside.
            inside_all = True
            for pt in test_pts:
                poly_tests += 1
                if cv2.pointPolygonTest(o["cnt"], pt, False) <= 0:
                    inside_all = False
                    break
            if inside_all:
                parent = o
                break  # smallest-first => immediate parent

        total_bbox_candidates += bbox_candidates
        total_poly_tests += poly_tests

        if parent is not None:
            mapping[parent["i"]].append(h["coords"])
            paired += 1
            if hidx < LOG_FIRST_N or (hidx + 1) % LOG_EVERY_N == 0:
                logger.info(
                    f"[pair_holes_to_areas] hole#{hidx} -> outer idx {parent['i']} "
                    f"(bbox candidates={bbox_candidates}, point tests={poly_tests})"
                )
        else:
            orphans += 1
            if hidx < LOG_FIRST_N or (hidx + 1) % LOG_EVERY_N == 0:
                logger.info(
                    f"[pair_holes_to_areas] hole#{hidx} has NO containing outer "
                    f"(bbox candidates={bbox_candidates}, point tests={poly_tests})"
                )

    # --- build normalized output: only outer rows, with their attached holes -------
    result = []
    # preserve original outer order (to match your input layering)
    for o in outers:
        result.append([o["coords"], mapping.get(o["i"], [])])

    dt = (time.perf_counter() - t0) * 1000.0
    logger.info(
        f"[pair_holes_to_areas] paired={paired}, orphans={orphans}, "
        f"avg bbox candidates per hole={total_bbox_candidates / max(1, len(hole_list)):.2f}, "
        f"avg point tests per hole={total_poly_tests / max(1, len(hole_list)):.2f}, "
        f"time={dt:.1f} ms"
    )

    return result

    
def get_by_layer(df,tags,sizes,settings,layers=None):
    params=get_parameters(df)
    logger.info(f"Parameters: {params}")
    large_w,large_h,new_w, new_h=sizes
    large_w=params['w']
    large_h=params['h']
    big_image = np.zeros((large_h,large_w,1), np.uint8)
    areas=get_coor_areas(df,layers=layers)
    areas=pair_holes_to_areas(areas, compact=params['compact'])
    mark_image_simple(big_image,areas)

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
        # Filter once up front
        rois = [r for r in rois if r['Id'] in layer_set]
        
    areas = []
    append = areas.append
    for r in rois:
        coords = r.get('ROICoordinate')
        if not coords:        # skip missing / empty
            continue
        # Treat anything other than explicit '1' as an area
        if r.get('NegativeROA') == '1':
            append([[], [coords]])     # hole-only entry
        else:
            append([coords, []])       # area (outer, no holes yet)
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