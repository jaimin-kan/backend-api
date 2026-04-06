import numpy as np
import cv2
import imutils


"""
annot_img-opencv image
"""
def get_annotations(annot_img,print_m=print):
    #isolate colors (green, red or blue)
    red_mask = cv2.inRange(annot_img, (0, 0, 50), (0, 0, 255))
    green_mask = cv2.inRange(annot_img, (0,  50,0), (0, 255, 0))
    blue_mask = cv2.inRange(annot_img, (50,0, 0), (255,0, 0))
    masks=[red_mask,green_mask,blue_mask]

    empty=annot_img.copy()
    empty[:]=255
    
    for mask in masks:
        color=empty.copy()
        color[np.where(mask)]=0
        if np.sum(mask)>100:
            print_m("found marks")
            grayscale = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            #find shapes
            lower = np.array([0])
            upper = np.array([240])
            shapeMask = cv2.inRange(grayscale, lower, upper)
            # find the contours in the mask
            cnts = cv2.findContours(
                shapeMask.copy(), 
                cv2.RETR_EXTERNAL, #get only orphan contours
                cv2.CHAIN_APPROX_NONE #saves all points so we can mean them later
            )
            cnts = imutils.grab_contours(cnts)
            print_m(f'found total areas:{len(cnts)}')
            filled=cv2.drawContours(grayscale, cnts, -1, color=(0, 0, 0), thickness=cv2.FILLED)
            invert = cv2.bitwise_not(filled)
            return [invert]     
    
    return []