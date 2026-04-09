import os
import numpy as np
import cv2
from loguru import logger
 
 
def self_match(org_path, annot_path, template_setting, fiducials=None,
               template_fiducials=None, mark_crosses=False, rigid=False,
               geojson_path=None, layers=None):
    """Warp annotations onto the print template using fiducial-based alignment.
 
    The result is a print-ready image: template frame with crosses,
    black inner area, and white annotation marks.
 
    Parameters
    ----------
    org_path : str
        Path to the target slide image (resized).
    annot_path : str
        Path to the warped annotation image (colored marks on white bg).
    template_setting : dict
        Template configuration with folder, dpi, etc.
    fiducials : list of (x, y)
        Detected fiducial positions on the target slide image.
    template_fiducials : list of (x, y)
        Corresponding fiducial positions on the template.
    mark_crosses : bool
        Whether to draw fiducial markers on the check image.
    rigid : bool
        Use affine (rigid) transform instead of homography.
 
    Returns
    -------
    result : numpy array
        Print-ready image: template + black bg + white annotations.
    check_img : numpy array
        Visual verification: green bg + template + tissue + annotations.
    """
    org_img = cv2.imread(org_path)
    annot_img = cv2.imread(annot_path)
 
    if org_img is None:
        logger.error(f"Failed to read org image: {org_path}")
        return None, None
    if annot_img is None:
        logger.error(f"Failed to read annotation image: {annot_path}")
        return None, None
 
    # Load template images
    folder = template_setting.get('folder', 'm84_v1')
    template_path = f"{folder}/template.png"
    template_bg_path = f"{folder}/template_bg.png"
 
    if(template_path is None or not os.path.exists(template_path)):
        logger.error(f"Template image not found: {template_path}")
        return None, None
       
 
    template_img = cv2.imread(template_path)
    template_bg = cv2.imread(template_bg_path)
 
    if template_img is None:
        logger.error(f"Failed to read template: {template_path}")
        return None, None
 
    template_h, template_w = template_img.shape[:2]
    out_size = (template_w, template_h)
 
    # Resize annotation to match org if needed
    if annot_img.shape[:2] != org_img.shape[:2]:
        annot_img = cv2.resize(annot_img, (org_img.shape[1], org_img.shape[0]),
                               interpolation=cv2.INTER_AREA)
 
    # Compute homography from slide fiducials to template fiducials
    if (fiducials is not None and template_fiducials is not None
            and len(fiducials) >= 3 and len(template_fiducials) >= 3):
        src_pts = np.array(fiducials, dtype=np.float32)
        dst_pts = np.array(template_fiducials, dtype=np.float32)
 
        n_pts = min(len(src_pts), len(dst_pts))
        src_pts = src_pts[:n_pts]
        dst_pts = dst_pts[:n_pts]
 
        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if H is None:
            logger.error("Homography estimation failed")
            return None, None
    else:
        logger.error("Fiducials required for self_match")
        return None, None
 
    # Warp slide and annotations into template space
    warped_org = cv2.warpPerspective(org_img, H, out_size)
    warped_annot = cv2.warpPerspective(annot_img, H, out_size)
 
    # --- MAIN RESULT: template + black inner + white annotations ---
    # Start with template frame (has crosses pattern)
    result = template_img.copy()
 
    # Create inner area mask from template_bg
    # template_bg: black = inner slide area, white = outer/frame area
    if template_bg is not None:
        inner_mask = cv2.cvtColor(template_bg, cv2.COLOR_BGR2GRAY)
        # Inner area is where template_bg is dark (< 128)
        inner_mask = (inner_mask < 128).astype(np.uint8) * 255
    else:
        # Fallback: inner area is where template is white
        template_gray = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)
        inner_mask = (template_gray > 240).astype(np.uint8) * 255
 
    # Make inner area black
    result[inner_mask > 0] = [0, 0, 0]
 
    # Annotation mask from warped_annot — matches exe pipeline exactly:
    # send_to_match.py renders at full GeoJSON resolution (geojson_path_to_big_image)
    # → resizes to TARGET_IMG_H with INTER_AREA → passes as annot_path
    # → we warpPerspective it to template space above (warped_annot)
    # The exe does the same: full-res render → resize → homography warp → threshold
    annot_gray = cv2.cvtColor(warped_annot, cv2.COLOR_BGR2GRAY)
    annot_not_white = (annot_gray < 250).astype(np.uint8) * 255
    annot_not_black = (annot_gray > 5).astype(np.uint8) * 255
    has_content = cv2.bitwise_and(annot_not_white, annot_not_black)
    annot_mask = cv2.bitwise_and(has_content, inner_mask)
 
    # Make annotation regions solid white in result
    result[annot_mask > 0] = [255, 255, 255]
 
    # --- CHECK IMAGE ---
    green_bg = np.full_like(template_img, (0, 255, 0), dtype=np.uint8)
 
    overlay = template_img.copy()
 
    warped_gray = cv2.cvtColor(warped_org, cv2.COLOR_BGR2GRAY)
    tissue_present = (warped_gray > 5) & (inner_mask > 0)
    overlay[tissue_present] = warped_org[tissue_present]
 
    if np.any(annot_mask > 0):
        overlay[annot_mask > 0] = [0, 255, 0]
 
    check_img = cv2.addWeighted(green_bg, 0.4, overlay, 0.6, 0)
 
    # Full opacity tissue
    check_img[tissue_present] = warped_org[tissue_present]
 
    # Full opacity annotation
    if np.any(annot_mask > 0):
        check_img[annot_mask > 0] = [0, 255, 0]
 
    # Preserve template borders + black guard bands
    template_mask = np.any(template_img < 250, axis=2)
    check_img[template_mask] = template_img[template_mask]
 
    if mark_crosses and fiducials:
        for fid in fiducials:
            pt = cv2.perspectiveTransform(
                np.array([[[fid[0], fid[1]]]], dtype=np.float32), H
            )[0][0]
            cv2.circle(check_img, (int(pt[0]), int(pt[1])), 10, (0, 0, 255), -1)
 
    # Rotate 90° CCW to match expected horizontal/landscape orientation
    check_img = cv2.rotate(check_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
 
    logger.info("self_match completed")
    return result, check_img