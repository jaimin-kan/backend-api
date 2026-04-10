import cv2
import numpy as np
from cross_detection import template_detection as td
from cross_detection import cross_match_sgh as cms
from cross_detection import utils as cd_utils
from loguru import logger


class FiducialDetector:
    def __init__(self, template_setting, shrink_size=1200):
        self.template_setting = template_setting
        self.shrink_size = shrink_size
        self.template_cross_centers = None

        logger.info("Initializing FiducialDetector...")

        # Configure laser mark handling
        logger.info(f"Setting DELETE_LASER_MARKS to {template_setting.get('ignore_laser_marks', False)}")
        td.DELETE_LASER_MARKS = template_setting.get('ignore_laser_marks', False)

        # Initialize template detection kernels
        folder = template_setting['folder']
        template_path = f"{folder}/template_kernel.png"
        min_fid_path = f"{folder}/min_fid_kernel.png"
        logger.info(f"Initializing fiducial detection kernels...{template_setting}")
        td.init_kernels(template_path, min_fid_path)

    def find_fiducials(self, img_path, scan_type=None, manual_fiducials=None):
        # Use manual fiducials if configured
        if self.template_setting.get('manual', False):
            manual_pts = self.template_setting.get('manual_points', {})
            if manual_pts:
                fiducials = [(p[0], p[1]) for p in manual_pts.values()]
                logger.info(f"Using {len(fiducials)} manual fiducials")
                self.set_fid_centers()
                return fiducials

        # Auto-detect using template-based detection
        try:
            logger.info("Attempting template-based fiducial detection...")
            fiducials = td.get_crosses_extensive(
                img_path, scan_type=scan_type, shrink_size=self.shrink_size
            )
            if fiducials is not None and len(fiducials) > 0:
                logger.info(f"Template detection found {len(fiducials)} fiducials")
                self.set_fid_centers()
                return fiducials
        except Exception as e:
            logger.warning(f"Template-based detection failed: {e}")

        # Fallback to cross-based detection
        logger.info("Falling back to cross-based fiducial detection...")
        try:
            crosses = cms.get_crosses_extensive(img_path)
            if crosses is not None:
                fiducials = self.get_fixed_fid(crosses)
                logger.info(f"Cross detection found {len(fiducials)} fiducials")
                self.set_fid_centers()
                return fiducials
        except Exception as e:
            logger.warning(f"Cross-based detection failed: {e}")

        logger.error("All fiducial detection methods failed")
        return None

    def get_fixed_fid(self, crosses_dict):
        """Convert cross detection result (list of dicts) to list of (x, y) tuples."""
        fiducials = []
        for c in crosses_dict:
            cx, cy = c['center']
            fiducials.append((float(cx), float(cy)))
        return fiducials

    def set_fid_centers(self):
        """Set template_cross_centers in NON-rotated template space.

        The compiled exe (batch 130) stores cross centers in the original
        template coordinate space (5000x15000), NOT the rotated space.
        """
        folder = self.template_setting['folder']
        # Use the FULL-SIZE template kernel (5000x15000) with green fiducial markers
        template_path = f"{folder}/full_template_kernel.png"

        # Get fiducial positions in NON-rotated template space
        non_rotated_fids, _ = td.get_min_fid_loc(template_path, rotate=False)
        self.template_cross_centers = non_rotated_fids
        logger.info(f"Template cross centers: {self.template_cross_centers}")

        # Also store them as lettered keys in template_setting for compatibility
        letter_dict = cd_utils.list_to_letter_dict(self.template_cross_centers)
        self.template_setting.update(letter_dict)

    def compute_homography(self, fiducials):
        """Compute template→slide homography matrix (same as exe).

        The exe computes findHomography(template_pts, slide_pts) in
        fiducial_detector.py and passes the matrix to self_match.
        """
        src_pts = np.array(self.template_cross_centers, dtype=np.float32)
        dst_pts = np.array(fiducials, dtype=np.float32)
        n = min(len(src_pts), len(dst_pts))
        H, _ = cv2.findHomography(src_pts[:n], dst_pts[:n], method=0)
        logger.info(f"Template to slide homography matrix:\n{H}")
        self.homography = H
        return H

    @staticmethod
    def get_scale(crosses, tl_br_distance=43566):
        """Calculate pixel-to-micrometer scale from cross positions."""
        if len(crosses) >= 4:
            tl = np.array(crosses[0])
            br = np.array(crosses[3])
            dist = np.linalg.norm(tl - br)
            return dist / tl_br_distance
        return None

    def get_tissue_search_rect(self, fiducials, sizes):
        """Calculate tissue search rectangle in original image coordinates.

        Uses homography from slide fiducials to NON-rotated template fiducials,
        then inverse-transforms the template inner bounds to slide space.
        """
        large_w, large_h, new_w, new_h = sizes
        scale_x = large_w / new_w
        scale_y = large_h / new_h

        if self.template_cross_centers is not None and len(fiducials) >= 3 and len(self.template_cross_centers) >= 3:
            src_pts = np.array(fiducials, dtype=np.float32)
            dst_pts = np.array(self.template_cross_centers, dtype=np.float32)
            n = min(len(src_pts), len(dst_pts))
            H, _ = cv2.findHomography(src_pts[:n], dst_pts[:n], cv2.RANSAC, 5.0)

            if H is not None:
                # Get template inner bounds (already in non-rotated template space)
                left, right, top, bottom = td.get_template_inner_bounds(self.template_setting)

                # Define corners in non-rotated template space
                corners = np.array([
                    [left, top],
                    [right, top],
                    [right, bottom],
                    [left, bottom],
                ], dtype=np.float32)

                # Map template corners back to slide space via inverse homography
                H_inv = np.linalg.inv(H)
                slide_corners = cv2.perspectiveTransform(
                    corners.reshape(1, -1, 2), H_inv
                )[0]

                # Scale to original image coordinates
                slide_corners_large = slide_corners.copy()
                slide_corners_large[:, 0] *= scale_x
                slide_corners_large[:, 1] *= scale_y

                xs = slide_corners_large[:, 0]
                ys = slide_corners_large[:, 1]
                x_min = int(max(0, min(xs)))
                y_min = int(max(0, min(ys)))
                x_max = int(min(large_w, max(xs)))
                y_max = int(min(large_h, max(ys)))

                logger.info(f"Transformed rectangle corners in large image space: [({x_min}, {y_min}), ({x_max}, {y_min}), ({x_max}, {y_max}), ({x_min}, {y_max})]")
                return (x_min, y_min, x_max, y_max)

        # Fallback
        xs = [f[0] for f in fiducials]
        ys = [f[1] for f in fiducials]
        x_min = int(min(xs) * scale_x)
        y_min = int(min(ys) * scale_y)
        x_max = int(max(xs) * scale_x)
        y_max = int(max(ys) * scale_y)
        logger.info(f"Tissue search rect fallback: ({x_min}, {y_min}, {x_max}, {y_max})")
        return (x_min, y_min, x_max, y_max)

    def clean_mask_using_fiducials(self, mask, fiducials):
        """Clean a mask by keeping only the region within fiducials."""
        if fiducials is None or self.template_cross_centers is None:
            return mask
        return td.clean_mask_with_crosses(
            mask, fiducials, self.template_cross_centers, self.template_setting
        )
