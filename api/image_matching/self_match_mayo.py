################################################################
#################### image_matching (2.0.1) ####################
################################################################

import numpy as np
import cv2
from loguru import logger
import cross_detection.cross_match_mayo as cmm

def match(
    org_path,
    annot_path,
    template_setting,
    mark_crosses=False
):
    #try and get crosses on the tslide
    logger.info("Getting crosses for svs file..")
    cross_res=cmm.get_crosses_extensive(org_path)
    if cross_res is None:
        logger.error("Did not found crosses in svs image!")
        return None
    logger.info("Found crosses on the target slide image!")

    #match the tslide to the print format
    template_layer_img = cv2.imread(template_setting["template_layer_path"], 1)
    template_cross_img = cv2.imread(template_setting["template_cross_path"], 1)
    #slide crosses are ordered ->top left, top right, bottom left, bottom right
    #to match the template the template crosses should be in this order-> top right, bottom right, top left, bottom left
    template_cross_centers=[
        template_setting["top_right"],
        template_setting["bottom_right"],
        template_setting["top_left"],
        template_setting["bottom_left"]
    ]
    tslide_h_print, mask = cv2.findHomography(np.array([tuple(c["center"]) for c in cross_res]), np.array(template_cross_centers), cv2.RANSAC)
    
    # tslide_to_print
    annot_img=cv2.imread(annot_path, 1)
    final= cv2.warpPerspective(annot_img, tslide_h_print, (template_layer_img.shape[1],template_layer_img.shape[0]))
    
    #masks
    white_mask_annot=cv2.inRange(final, (254, 254, 254), (255, 255, 255))
    black_mask_template1=cv2.inRange(template_layer_img,(0,0,0),(1,1,1))
    black_mask_template2=cv2.inRange(template_cross_img,(0,0,0),(1,1,1))
    
    overlay1=template_layer_img.copy()
    overlay1[np.where(white_mask_annot & black_mask_template1)]=255

    overlay2=overlay1.copy()
    overlay2[np.where(black_mask_template2)]=0

    #check img
    background = cv2.imread(org_path)
    if mark_crosses:
        for c in cross_res:
            background = cv2.circle(background, (int(c["center_true_rec"][0]), int(c["center_true_rec"][1])), radius=1, color=(255, 0, 0), thickness=-1)
    background=cv2.warpPerspective(background, tslide_h_print, (template_layer_img.shape[1],template_layer_img.shape[0]))
    added_image = cv2.addWeighted(background,0.4,overlay2,0.1,0)

    return overlay2,added_image
