import cv2
import numpy as np
import cross_detection.template_detection as td
import cross_detection.utils as cd_utils
import cross_detection.old_4_fid_detection as ofd
from loguru import logger

class FiducialDetector:
    def __init__(self,template_setting, shrink_size=None):
        logger.info("Initializing FiducialDetector...")
        self.template_setting=template_setting
        self.set_fid_centers()
        self.fiducials_num = len(self.template_cross_centers)
        self.model=td if self.fiducials_num!=4 else ofd
        
        if self.fiducials_num!=4 and 'ignore_laser_marks' in self.template_setting:
            logger.info(f"Setting DELETE_LASER_MARKS to {self.template_setting['ignore_laser_marks']}")
            self.model.DELETE_LASER_MARKS = self.template_setting['ignore_laser_marks']

        self.shrink_size = shrink_size
        if self.fiducials_num!=4:
            logger.info(f"Initializing fiducial detection kernels...{self.template_setting}")
            self.model.init_kernels(f"{self.template_setting['folder']}/template_kernel.png",
                                 f"{self.template_setting['folder']}/min_fid_kernel.png")

    def get_tissue_search_rect(self, fiducials, sizes):
        src_pts = np.array(self.template_cross_centers, dtype=np.float32)
        dst_pts = np.array(fiducials, dtype=np.float32)  # slide space
        logger.info(f"Source points (template space): {src_pts}")
        logger.info(f"Destination points (slide space): {dst_pts}")
        template_to_tslide, _ = cv2.findHomography(src_pts, dst_pts, method=0)
        
        logger.info(f"Template to slide homography matrix:\n{template_to_tslide}")
        
        template_cross_img = cv2.imread(f"{self.template_setting['folder']}/template.png", cv2.IMREAD_GRAYSCALE)
        temp_rect=cd_utils.expand_point_2_rec(template_cross_img)
        # Apply homography to the rectangle corners
        rect_corners = np.array([[temp_rect[0], temp_rect[1]], [temp_rect[2], temp_rect[1]], [temp_rect[2], temp_rect[3]], [temp_rect[0], temp_rect[3]]], dtype=np.float32)
        logger.info(f"Rectangle corners in template space: {rect_corners}")
        transformed_corners = cv2.perspectiveTransform(rect_corners[None, :, :], template_to_tslide)[0]
        logger.info(f"Transformed rectangle corners: {transformed_corners}")
        # transfor to large image space
        large_w,large_h,org_w,org_h=sizes
        scale_x=large_w/org_w
        scale_y=large_h/org_h
        transformed_corners[:,0]*=scale_x
        transformed_corners[:,1]*=scale_y
        logger.info(f"Transformed rectangle corners in large image space: {transformed_corners}")
        
        #formt to (x_min, y_min, x_max, y_max)
        x_min, y_min = np.min(transformed_corners, axis=0)
        x_max, y_max = np.max(transformed_corners, axis=0)
        
        #shrink by 5% on each side to be safe
        shrink_x=(x_max-x_min)*0.02
        shrink_y=(y_max-y_min)*0.05
        x_min += shrink_x
        x_max -= shrink_x
        y_min += shrink_y
        y_max -= shrink_y
        
        return (int(x_min), int(y_min), int(x_max), int(y_max))

    def find_fiducials(self, img_path,scan_type=None,manual_fiducials=None):
        if self.template_setting.get('manual', False):
            logger.warning("Using manual fiducials!")
            if 'manual_points' in self.template_setting and self.template_setting['manual_points']:
                manual_fiducials = self.template_setting['manual_points']
                logger.warning(f"Manual fiducials provided in template settings: {manual_fiducials}")
                return self.get_fixed_fid(manual_fiducials)
            else:
                logger.error("No manual fiducials provided!")
                return None  
        else:
            if self.shrink_size:
                crosses = self.model.get_crosses_extensive(img_path, scan_type=scan_type, shrink_size=self.shrink_size)
            else:
                crosses = self.model.get_crosses_extensive(img_path, scan_type=scan_type)
            if crosses is None:
                logger.warning("Fiducials not found!")
            else:
                logger.info(f"Fiducials found at: {crosses}")
            return crosses

    def get_fixed_fid(self, crosses_dict):
        final_min_fid_locs=[]
        for i, cross in enumerate(crosses_dict.values()):
            loc_x=cross[0]
            loc_y=cross[1]
            final_min_fid_locs.append((loc_x,loc_y))
            logger.info(f"Fixed fid {i+1} position: x {loc_x}, y {loc_y} pixels")
        return final_min_fid_locs
    
    def set_fid_centers(self):
        if 'A' not in self.template_setting:
            logger.info("Template min fid location are not in preloaded settings...")
            logger.info("Searching for fiducials in image...")
            template_cross_centers,_ = td.get_min_fid_loc(f"{self.template_setting['folder']}/full_template_kernel.png", rotate=False)
            template_cross_dict = cd_utils.list_to_letter_dict(template_cross_centers)
            
            self.template_setting.update(template_cross_dict)
            self.template_cross_centers = template_cross_centers
            
            
        else:
            logger.info("Determining number of fiducials from template settings...")
            template_cross_centers = []
            i = 0
            while True:
                key = cd_utils._col_label_from_index(i)
                # accept either uppercase or lowercase keys in template_setting
                if key in self.template_setting:
                    template_cross_centers.append(self.template_setting[key])
                elif key.lower() in self.template_setting:
                    template_cross_centers.append(self.template_setting[key.lower()])
                else:
                    if i<1:
                        logger.warning(f"Fiducials were not found in template setting!")
                    break
                i += 1
            self.template_cross_centers = template_cross_centers
        
        logger.info(f"Template cross centers: {template_cross_centers}")
    
    def get_scale(crosses,tl_br_distance=43566):
        #find the distance between top left and bottom right
        tl_br=np.linalg.norm(np.array(crosses[0])-np.array(crosses[-1]))
        scale=tl_br/tl_br_distance#px/um
        return scale
    
    def clean_mask_using_fiducials(self,mask, fiducials):
        return self.model.clean_mask_with_crosses(mask, fiducials, self.template_cross_centers, self.template_setting)