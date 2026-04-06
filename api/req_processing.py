import os
import cv2
import numpy as np
import pandas as pd
import processing as pc
import consts_and_errors as cae
from PIL import Image
from loguru import logger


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
            #create batch dir
            batch_dir=cae.TEMP_IMAG_PATH+f"{bid}/"
            os.makedirs(os.path.dirname(batch_dir), exist_ok=True)

            logger.info(f"Processing settings {row['annotation_setting']}")
            settings=get_annotation_setting(row['annotation_setting'])
            #load annot image
            logger.info(f"Loading annotation image (STAGED)")
            annotation_img_save_path, sizes=load_annotation_img(row,bid)
            #load json and check layers
            json_df,json_areas=load_josn(row,bid)
            annot_mask_img_path=""#implement (settings)
            #load target image
            logger.info(f"Loading target images (STAGED)")
            targets_img_save_paths=load_annotation_img(row,bid)
            #create annotations
            # annot_save_path, total_annots_area=creat_annotaion_img(
            #     row,
            #     bid,
            #     json_df,
            #     json_areas,
            #     sizes,
            #     settings
            # )
            # row['total_annotations_area']=total_annots_area
            #send to match
            prints=[]
            for i,target in enumerate(targets_img_save_paths):
                try:
                    res,check_img=match_annotations(annotation_img_save_path,annot_mask_img_path,target)
                    saving_path=f"{cae.RES_PATH}{bid}/{row['id']}_{i}.png"
                    check_saving_path=f"{cae.RES_PATH}{bid}/check_{row['id']}_{i}.png"
                    save_with_dpi(res,saving_path)
                    save_with_dpi(check_img,check_saving_path)
                except Exception as e:
                    logger.error(f"Faild to process item id:{row['id']} target:({i}){target}")
                    saving_path="Faild"
                prints.append(saving_path)
            row['print']=prints
            #implement clean temp files
            #del_files([svs_save_path,annot_save_path])
        except Exception as e:
            logger.error(f"Faild to process item id:{row['id']}")
            if not issubclass(type(e), cae.Error):#if its not a custom error need to print to log
                logger.error(f"{e}")
                pc.error_print(e)
            row['errors']+=[f"{e}"]
    
    return row

def match_annotations(annotation_img_save_path,annot_mask_img_path,target):
    #fake images
    template_cross_img = cv2.imread(cae.TEMPLATE_SETTING["template_cross_path"], 1).copy()
    return template_cross_img,template_cross_img

def load_annotation_img(row,bid):
    path=row['annotation_img']
    logger.info(f"Loading and resizing {path.split('.')[-1]} file:{path}")
    # ds_img, large_w,large_h,new_w,new_h=get_annot_image(path,target_h=cae.TARGET_IMG_H)
    annot_img_save_path=cae.TEMP_IMAG_PATH+f"{bid}/annot_img_{row['id']}.jpeg"
    os.makedirs(os.path.dirname(annot_img_save_path), exist_ok=True)
    # ds_img.save(svs_save_path)
    # return annot_img_save_path,[large_w,large_h,new_w,new_h]
    return annot_img_save_path,[1,1,1,1]

def load_target_imgs(row,bid):
    paths=[]
    for i,path in enumerate(row['target_imgs']):
        logger.info(f"Loading and resizing {path.split('.')[-1]} file:{path}")
        # ds_img, large_w,large_h,new_w,new_h=get_annot_image(path,target_h=cae.TARGET_IMG_H)
        target_img_save_path=cae.TEMP_IMAG_PATH+f"{bid}/target_img_{i}_{row['id']}.jpeg"
        path.append(target_img_save_path)
        # ds_img.save(svs_save_path)
        # return annot_img_save_path,[large_w,large_h,new_w,new_h]
    return paths

def load_josn(row,bid):
    path=row['json']
    layers=row['layers']

    if len(layers)<1:
        raise cae.NotLayers(bid,row['id'])
    
    logger.info(f"Loading JSON file:{path}")
    # json_df,json_areas=get_areas(path)
    # for layer in layers:
    #     if layer not in json_areas.keys():
    #         raise cae.LayerNotFoundInJSON(layer,path)
    # return json_df,json_areas
    return pd.DataFrame(),{}

def save_with_dpi(cs_img,path,dpi=cae.DPI):
    RGBimage = cv2.cvtColor(cs_img, cv2.COLOR_BGR2RGB)
    PILimage = Image.fromarray(RGBimage)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    PILimage.save(path, dpi=dpi)

def get_annotation_setting(dic):
    settings=cae.Setting()
    if type(dic)==type({}):
        if "action" in dic:
            settings.action=cae.Action(dic['action'])
        if "scale" in dic:
            settings.scale=float(dic['scale'])
        if "u_threshold" in dic:
            settings.u_threshold=float(dic['u_threshold'])
        if "l_threshold" in dic:
            settings.l_threshold=float(dic['l_threshold'])
    return settings

def checks(df):
    df["check"]=True
    df["errors"]=np.empty((len(df), 0)).tolist()
    return df.apply(lambda row:check_files(row),axis=1)

#check if files exists
def check_files(row):
    for col in ['annotation_img','json']:
        if not os.path.exists(row[col]):
            row['check']=False
            row['errors']+=[f"{cae.FileNotFound(row[col])}"]
    for target in row['target_imgs']:
        if not os.path.exists(target):
            row['check']=False
            row['errors']+=[f"{cae.FileNotFound(target)}"]
    return row