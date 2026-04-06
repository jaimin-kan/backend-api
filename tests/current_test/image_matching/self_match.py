################################################################
#################### image_matching (2.1.2) ####################
################################################################

import numpy as np
import cv2
from loguru import logger

def self_match(
    org_path,
    annot_path,
    template_setting,
    fiducials=None,
    template_fiducials=None,
    mark_crosses=False,
    rigid=False,
):
    
    if fiducials is None:
        logger.error("Required fiducials not provided. Please provide fiducials for the slide.")
        return None
    if template_fiducials is None:
        logger.error("Required template fiducials not provided. Please provide fiducials for the template.")
        return None

    

    #match the tslide to the print format
    template_layer_img = cv2.imread(f"{template_setting['folder']}/template_bg.png", cv2.IMREAD_GRAYSCALE)
    template_cross_img = cv2.imread(f"{template_setting['folder']}/template.png", cv2.IMREAD_GRAYSCALE)
    #slide crosses are ordered ->top left, top right, bottom left, bottom right
    #to match the template the template crosses should be in this order-> top right, bottom right, top left, bottom left
    
    src_pts = np.array(fiducials, dtype=np.float32)  # slide space
    dst_pts = np.array(template_fiducials, dtype=np.float32)  # template space

    logger.info(f"Slide crosses (src_pts) number: {len(src_pts)}")
    logger.info(f"Template crosses (dst_pts) number: {len(dst_pts)}")
    # --- Estimate geometric transform ---
    if not rigid:
        # Original behavior: full projective homography (perspective DOF).
        # cv2.findHomography returns 3x3 matrix H suitable for warpPerspective.
        tslide_to_print, mask_inliers = cv2.findHomography(
            src_pts, dst_pts, method=0)
        if tslide_to_print is None:
            logger.error("Homography estimation failed")
            return None, None
        use_perspective = True
    else:
        # New behavior: affine fit (no perspective).
        # estimateAffine2D returns 2x3 matrix A for warpAffine.
        tslide_to_print, inliers = cv2.estimateAffine2D(
            src_pts, dst_pts, method=0)
        if tslide_to_print is None:
            logger.error("Affine estimation failed")
            return None, None
        use_perspective = False

    # --- Load / binarize annotation mask ---
    annot_img = cv2.imread(annot_path, cv2.IMREAD_GRAYSCALE)
    if annot_img is None:
        logger.error(f"Failed to read annotation image: {annot_path}")
        return None, None

    _, annot_bin = cv2.threshold(annot_img, 125, 255, cv2.THRESH_BINARY)

    H, W = template_layer_img.shape[:2]

    # Warp annotation mask into template space
    if use_perspective:
        final_mask = cv2.warpPerspective(
            annot_bin,
            tslide_to_print,
            (W, H),
            flags=cv2.INTER_NEAREST,  # preserve mask labels
            borderValue=0,
        )
    else:
        final_mask = cv2.warpAffine(
            annot_bin,
            tslide_to_print,
            (W, H),
            flags=cv2.INTER_NEAREST,
            borderValue=0,
        )

    # Build masks on templates (tolerant black detection)
    _, black_mask_template1 = cv2.threshold(
        template_layer_img, 125, 255, cv2.THRESH_BINARY_INV
    )
    _, black_mask_template2 = cv2.threshold(
        template_cross_img, 125, 255, cv2.THRESH_BINARY_INV
    )

    # Compose overlay in grayscale using bitwise ops
    # Put white where both the annot mask and template layer are black
    overlap_mask = cv2.bitwise_and(final_mask, black_mask_template1)
    overlay1 = cv2.bitwise_or(template_layer_img, overlap_mask)

    # Remove cross marks (zero where template_cross is black)
    logger.warning(
        f"overlay1 shape: {overlay1.shape}, black_mask_template2 shape: {black_mask_template2.shape} "
    )
    overlay2 = cv2.bitwise_and(overlay1, cv2.bitwise_not(black_mask_template2))

    # --- Visualization blend ---
    background = cv2.imread(org_path, cv2.IMREAD_COLOR)
    if background is None:
        logger.error(f"Failed to read original slide image: {org_path}")
        return overlay2, None

    if mark_crosses:
        for (x, y) in src_pts:
            background = cv2.circle(
                background,
                (int(x), int(y)),
                radius=1,
                color=(255, 0, 0),
                thickness=-1,
            )

    if use_perspective:
        background_warped = cv2.warpPerspective(
            background,
            tslide_to_print,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderValue=(0, 0, 0),
        )
    else:
        background_warped = cv2.warpAffine(
            background,
            tslide_to_print,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderValue=(0, 0, 0),
        )

    overlay2_bgr = cv2.cvtColor(overlay2, cv2.COLOR_GRAY2BGR)

    # turn white (255,255,255) into green for visibility
    overlay2_bgr[np.where((overlay2_bgr == [255, 255, 255]).all(axis=2))] = [0, 255, 0]

    alpha = 0.6
    mask = overlay2 > 0  # boolean mask

    # exclude mask in x axis from ~1%..10% and last ~10%..1%
    Wmask = mask.shape[1]
    wall = int(Wmask * 0.01)
    mask[:, 3 * wall : 10 * wall] = False
    mask[:, -9 * wall : -3 * wall] = False

    out = background_warped.copy()
    out[mask] = (
        background_warped[mask] * (1 - alpha) + overlay2_bgr[mask] * alpha
    ).astype(np.uint8)

    # zero out where template_cross is black
    out[black_mask_template2 > 0] = (0, 0, 0)

    added_image = out

    return overlay2, added_image