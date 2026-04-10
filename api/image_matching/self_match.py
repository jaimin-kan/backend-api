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
    homography=None,
):

    if fiducials is None:
        logger.error("Required fiducials not provided.")
        return None, None
    if template_fiducials is None:
        logger.error("Required template fiducials not provided.")
        return None, None

    #match the tslide to the print format
    template_layer_img = cv2.imread(f"{template_setting['folder']}/template_bg.png", cv2.IMREAD_GRAYSCALE)
    template_cross_img = cv2.imread(f"{template_setting['folder']}/template.png", cv2.IMREAD_GRAYSCALE)

    logger.info(f"Slide crosses (src_pts) number: {len(fiducials)}")
    logger.info(f"Template crosses (dst_pts) number: {len(template_fiducials)}")

    # Use pre-computed homography from fiducial_detector (template→slide)
    # This matches the exe which computes H in fiducial_detector.py
    if homography is not None:
        tslide_to_print = homography
        use_perspective = True
    elif not rigid:
        src_pts = np.array(fiducials, dtype=np.float32)
        dst_pts = np.array(template_fiducials, dtype=np.float32)
        tslide_to_print, _ = cv2.findHomography(src_pts, dst_pts, method=0)
        if tslide_to_print is None:
            logger.error("Homography estimation failed")
            return None, None
        use_perspective = True
    else:
        src_pts = np.array(fiducials, dtype=np.float32)
        dst_pts = np.array(template_fiducials, dtype=np.float32)
        tslide_to_print, _ = cv2.estimateAffine2D(src_pts, dst_pts, method=0)
        if tslide_to_print is None:
            logger.error("Affine estimation failed")
            return None, None
        use_perspective = False

    # --- Load / binarize annotation mask ---
    annot_img = cv2.imread(annot_path, cv2.IMREAD_GRAYSCALE)
    if annot_img is None:
        logger.error(f"Failed to read annotation image: {annot_path}")
        return None, None

    _, annot_bin = cv2.threshold(annot_img, 240, 255, cv2.THRESH_BINARY_INV)

    H, W = template_layer_img.shape[:2]

    # Warp annotation mask into template space
    if use_perspective:
        # When using pre-computed template→slide homography, use WARP_INVERSE_MAP
        # so warpPerspective uses the matrix directly as inverse mapping
        warp_flags = cv2.INTER_NEAREST
        if homography is not None:
            warp_flags |= cv2.WARP_INVERSE_MAP
        final_mask = cv2.warpPerspective(
            annot_bin,
            tslide_to_print,
            (W, H),
            flags=warp_flags,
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
        for (x, y) in np.array(fiducials, dtype=np.float32):
            background = cv2.circle(
                background,
                (int(x), int(y)),
                radius=1,
                color=(255, 0, 0),
                thickness=-1,
            )

    if use_perspective:
        bg_warp_flags = cv2.INTER_LINEAR
        if homography is not None:
            bg_warp_flags |= cv2.WARP_INVERSE_MAP
        background_warped = cv2.warpPerspective(
            background,
            tslide_to_print,
            (W, H),
            flags=bg_warp_flags,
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