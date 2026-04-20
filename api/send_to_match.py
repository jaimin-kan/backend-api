from PIL import Image
import numpy as np
import cv2
import os
import json
from datetime import datetime
import consts_and_errors as cae
import processing as pc
from loguru import logger
import image_matching.self_match as self_im
import image_matching.seq_match as seq_im
import image_matching.unstained_match as unstained_im
import image_matching.utils as utils_im
import json2marks.qgeo_annotations as qgeo
import json2marks.json_read_geo as js_geo
import json2marks.json_read_his as js_his
from cross_detection.fiducial_detector import FiducialDetector

from config_manager import config_manager


def match(df,bid):
    df=checks(df)
    logger.info(df)
    
    if "annotation_setting" not in df.columns:
        df["annotation_setting"]=np.nan
    try:
        df=df.apply(lambda row:process_item(row,bid),axis=1)    
        return df,cae.Status.Finished
    except Exception as e:
        logger.error(f"Faild to process batch {bid}")
        logger.error(f"{e}")
        pc.error_print(e)
        return df,cae.Status.Failed

def process_item(row,bid):
    logger.info(f"Starting to work on track id {row['id']}")
    if row['check']:#only work on checked tasks
        try:
            logger.info(f"Working on track id {row}")
            settings=get_annotation_setting(row['annotation_setting'])
            
            current_template_setting = config_manager.get_template_setting()
            logger.info(f"Using template setting (match): type_deduced dpi={current_template_setting.get('dpi')} top_right={current_template_setting.get('top_right')} bottom_right={current_template_setting.get('bottom_right')} top_left={current_template_setting.get('top_left')} bottom_left={current_template_setting.get('bottom_left')}")
            logger.debug(f"Full template setting object: {current_template_setting}")
            
            #roche pre processing handling
            if settings.roche:
                if settings.json_t.value not in ["his","qc"]:
                    logger.error(f"Roche pre processing is only supported for his and qc json type!")
                    raise cae.Error("Roche pre processing is only supported for his and qc json type!")
                row[cae.JSON_PATH_FIELED]=js_his.rotate_json(row[cae.JSON_PATH_FIELED])
                row[cae.ANNOTAION_IMG_PATH_FIELED]=pc.extract_roche_tif(row[cae.ANNOTAION_IMG_PATH_FIELED])


            logger.info("built annotations!")

            geojson=qgeo.QGeoAnnotations(row[cae.JSON_PATH_FIELED],settings.json_t)
            #save original annotation mask image
            # big_im_annot_mask,annot_area=js_geo.geojson_path_to_big_image(geojson.geojson_path,layers=row[cae.LAYERS_FIELED])
            # re_im_annot_mask=cv2.resize(big_im_annot_mask,(round(big_im_annot_mask.shape[1]*cae.TARGET_IMG_H/big_im_annot_mask.shape[0]), cae.TARGET_IMG_H),interpolation=cv2.INTER_AREA)
            # annotated_save_path=cae.TEMP_IMAG_PATH+f"{bid}/annotated_{row['id']}.jpeg"
            # os.makedirs(os.path.dirname(annotated_save_path), exist_ok=True)
            # cv2.imwrite(annotated_save_path, re_im_annot_mask)
            
            #send to match
            for i,tslide_svs_path in enumerate(row[cae.TARGETS_IMG_PATH_ARRAY_FIELED]):
                #load and resize target svs
                tslide_resized_path, sizes=load_svs(tslide_svs_path,row,bid,prefix=f"tslide_{i}",save=True)
                logger.info(f"Loaded and resized target svs saved at {tslide_resized_path}")
                
                #get fiducials for the target slide
                fiducials, rect, template_fiducials, homography = get_fiducials(tslide_resized_path,current_template_setting,sizes,cae.SCAN_TYPES_TO_PROCESS[1])
                
                logger.info(f"Matching track id {row['id']} with target {tslide_svs_path}")
                scan_type_target = cae.SCAN_TYPES_TO_PROCESS[1] if len(cae.SCAN_TYPES_TO_PROCESS) > 1 else None
                if scan_type_target and scan_type_target.lower() == "unstained":
                    logger.info(f"Using unstained (modern-ui per-tissue VALIS) pipeline for target")
                    res_annot_data,(n_w,n_h)=unstained_im.warp_annotations_unstained(
                        row[cae.ANNOTAION_IMG_PATH_FIELED],
                        tslide_svs_path,
                        geojson.geojson_path,
                        tissue_areas=[None,rect],
                        original_json_path=row[cae.JSON_PATH_FIELED],
                    )
                else:
                    res_annot_data,(n_w,n_h)=seq_im.warp_annotations(
                        row[cae.ANNOTAION_IMG_PATH_FIELED],
                        tslide_svs_path,
                        geojson.geojson_path,
                        scan_types=cae.SCAN_TYPES_TO_PROCESS,tissue_areas=[None,rect]
                    )
                if res_annot_data is None:
                    logger.error(f"Failed to match annotations for track id {row['id']} with target {tslide_svs_path}")
                    raise cae.Error(f"Failed to match annotations for track id {row['id']} with target {tslide_svs_path}")
                
                # save new geojson using tslide name and set right settigns
                geojson_res_path=cae.RES_PATH+f"{bid}/"+os.path.splitext(os.path.basename(tslide_svs_path))[0]+"_annotations.geojson"
                os.makedirs(os.path.dirname(geojson_res_path), exist_ok=True)
                with open(geojson_res_path, "w") as f:
                    json.dump(res_annot_data, f)
                #fix props
                props=js_geo.get_geojson_properties(geojson.geojson_path)
                props["image"] = {
                    "Width": n_w,
                    "Height": n_h,
                    "MicronPerPixels": props.get("image").get("MicronPerPixels"),
                    "FileName": os.path.basename(geojson_res_path),
                }

                js_geo.set_geojson_properties(geojson_res_path,props,output_path=geojson_res_path)
                
                big_im_res,area=js_geo.geojson_path_to_big_image(geojson_res_path,layers=row[cae.LAYERS_FIELED])
                
                img_res=cv2.resize(big_im_res,(round(n_w*cae.TARGET_IMG_H/n_h), cae.TARGET_IMG_H),interpolation=cv2.INTER_AREA)
                
                #save results
                warped_annot_save_path=cae.TEMP_IMAG_PATH+f"{bid}/warped_annot_{row['id']}.jpeg"
                os.makedirs(os.path.dirname(warped_annot_save_path), exist_ok=True)
                cv2.imwrite(warped_annot_save_path, img_res)
                
                res,check_img=self_im.self_match(
                    tslide_resized_path,
                    warped_annot_save_path,
                    current_template_setting,
                    fiducials=fiducials,
                    template_fiducials=template_fiducials,
                    homography=homography,
                )
                
                
                row['total_annotations_area']=area
                # row['total_annotations_area_transformed']=px_annot_targ
                # logger.info(f"Area change from original to target:{area}->{px_annot_targ}, change:{100*px_annot_targ/area-100}%")
                target_file_name=os.path.basename(tslide_svs_path)
                saving_path=f"{cae.RES_PATH}{bid}/{row['id']}_{i}_{target_file_name}.png"
                check_saving_path=f"{cae.RES_PATH}{bid}/check_{row['id']}_{i}_{target_file_name}.png"
                save_with_dpi(res,saving_path)
                save_with_dpi(check_img,check_saving_path)
                row[f"print_{i}"]=saving_path
            #clean up
            # del_files([annotated_save_path]+targets_save_paths)
        except Exception as e:
            logger.error(f"Faild to process item id:{row['id']}")
            if not issubclass(type(e), cae.Error):#if its not a custom error need to print to log
                logger.error(f"{e}")
                pc.error_print(e)
            row['errors']+=[f"{e}"]
    
    return row

def checks(df):
    df["check"]=True
    df["errors"]=np.empty((len(df), 0)).tolist()
    
    #check if files exists
    def check_files(row):
        for col in [cae.ANNOTAION_IMG_PATH_FIELED,cae.JSON_PATH_FIELED]:
            if not os.path.exists(row[col]):
                row['check']=False
                row['errors']+=[f"{cae.FileNotFound(row[col])}"]
        for path in row[cae.TARGETS_IMG_PATH_ARRAY_FIELED]:
            if not os.path.exists(path):
                row['check']=False
                row['errors']+=[f"{cae.FileNotFound(path)}"]
        return row

    return df.apply(lambda row:check_files(row),axis=1)

def get_annotation_setting(dic):
    settings=cae.Setting()
    if type(dic)==type({}):
        if "action" in dic:
            settings.action=cae.Action(dic['action'])

        jst=cae.JSON_T
        if "json_type" in dic:
            jst=qgeo.QAnnotationType(dic['json_type'])
        settings.json_t=jst

        if "roche" in dic:
            settings.roche=bool(dic['roche'])
        
        if "scale" in dic:
            settings.scale=float(dic['scale'])
        if "u_threshold" in dic:
            settings.u_threshold=float(dic['u_threshold'])
        if "l_threshold" in dic:
            settings.l_threshold=float(dic['l_threshold'])
        if "he_samples" in dic:
            settings.he_samples=int(dic['he_samples'])
        if "target_samples" in dic:
            settings.target_samples=int(dic['target_samples'])

    logger.info(f"settings:{settings}")
    return settings

def get_fiducials(resized_img_path, template_setting, sizes,scan_type):
    logger.info(f"Detecting fiducials in {resized_img_path}")
    fd=FiducialDetector(template_setting)
    fiducials=fd.find_fiducials(resized_img_path,scan_type=scan_type)
    if fiducials is None:
        logger.error("Did not found fiducials in svs image!")
        raise cae.NoFiducialsFound(resized_img_path)
    logger.info("Found fiducials on the target slide image!")
    template_fiducials=fd.template_cross_centers
    homography=fd.compute_homography(fiducials)
    rect=fd.get_tissue_search_rect(fiducials, sizes)
    logger.info(f"Calculated tissue search rectangle: {rect}")
    return fiducials,rect,template_fiducials,homography

def load_svs(path,row,bid,prefix="svs",save=True):
    logger.info(f"Loading and resizing svs file:{path}")
    ds_img, large_w,large_h,new_w,new_h=utils_im.get_annot_image(path,target_h=cae.TARGET_IMG_H)
    s=[large_w,large_h,new_w,new_h]
    logger.info(f"sizes:{s}")
    svs_save_path=cae.TEMP_IMAG_PATH+f"{bid}/{prefix}_{row['id']}.png"
    os.makedirs(os.path.dirname(svs_save_path), exist_ok=True)
    image=np.array(ds_img)
    cv2.imwrite(svs_save_path, image)
    # ds_img.save(svs_save_path)
    #close the PIL image to free memory
    logger.info(f"Saved resized svs at {svs_save_path}")
    return svs_save_path,s

def save_with_dpi(cs_img,path,save_history=True):
    dpi=config_manager.get_template_setting()["dpi"]
    rotation_deg= config_manager.get_template_rotation()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    if save_history:
        history_dir=os.path.dirname(path)+"/history/"
        os.makedirs(history_dir, exist_ok=True)
    
    if len(cs_img.shape) == 2:
        rgba = cv2.cvtColor(cs_img, cv2.COLOR_GRAY2RGBA)
    elif len(cs_img.shape) == 3:
        rgba = cv2.cvtColor(cs_img, cv2.COLOR_BGR2RGBA)
    elif len(cs_img.shape) == 4:
        rgba = cs_img.copy()

    PILimage = Image.fromarray(rgba)

    logger.info(f"Saving result -> path={path} dpi={dpi} rotation={rotation_deg}")
    if rotation_deg == 90:
        PILimage = PILimage.transpose(Image.ROTATE_90)
    elif rotation_deg == 180:
        PILimage = PILimage.transpose(Image.ROTATE_180)
    elif rotation_deg == 270:
        PILimage = PILimage.transpose(Image.ROTATE_270)
    
    PILimage.save(path, format="PNG", dpi=dpi)
    if save_history:
        #save with timestamp
        timestamp=datetime.now().strftime("%Y%m%d_%H%M%S")
        PILimage.save(history_dir+os.path.splitext(os.path.basename(path))[0]+"_"+timestamp+".png", format="PNG", dpi=dpi)

def del_files(files):
    for file in files:
        if not os.path.exists(file):
            cae.FileNotFound(file,message="File to delete was not found!")
        else:
            os.remove(file)