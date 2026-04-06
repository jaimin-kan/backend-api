"""
Debug cross detection - visualize what the detector actually sees
"""
import os
os.add_dll_directory(f'{os.getcwd()}\\openslide\\openslide-win64-20171122\\bin')

import cv2
import numpy as np
import openslide
from cross_detection.cross_match_sgh import get_cross_kernel, get_contour_dict, filter_crosses_by_pos, METHOD

TARGET_PATH = r"C:\Users\Sreenesh.Reddy\Desktop\PrintMatch2\5x\D112227-056-012-5XTargetScan-2026-02-09_12_00_42.svs"
os.makedirs("test_output", exist_ok=True)

# Load 5x slide at pipeline resolution
slide = openslide.OpenSlide(TARGET_PATH)
w, h = slide.dimensions
new_w = round(1500 * w / h)
level = slide.get_best_level_for_downsample(h / 1500)
img = slide.read_region((0, 0), level, slide.level_dimensions[level])
img = img.convert("RGB").resize((new_w, 1500))
img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
slide.close()

print(f"Image shape: {img_bgr.shape}")

# Try different kernel factors
for factor in [1.5, 2.1, 2.2, 2.5]:
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_inv = 255 - img_gray

    kernel = get_cross_kernel(factor=factor)
    res = cv2.filter2D(img_inv, -1, cv2.flip(kernel, -1), borderType=cv2.BORDER_CONSTANT)

    # Save the convolution result
    cv2.imwrite(f"test_output/conv_result_f{factor}.jpg", res)

    # Get white areas (high response to cross kernel)
    shapeMask = cv2.inRange(res, np.array([254]), np.array([255]))
    cv2.imwrite(f"test_output/mask_f{factor}.jpg", shapeMask)

    # Find contours
    cnts, _ = cv2.findContours(shapeMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Draw ALL detected contours on the image
    debug_img = img_bgr.copy()
    cnt_dics = []
    for c in cnts:
        dic = get_contour_dict(c)
        if dic is not None:
            cnt_dics.append(dic)

    print(f"\nFactor {factor}: Found {len(cnt_dics)} contours")
    for i, d in enumerate(cnt_dics):
        cx, cy = int(d['center'][0]), int(d['center'][1])
        x, y, w, h = d['true_rec']
        print(f"  Contour {i}: center=({cx},{cy}), size={w}x{h}")
        cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(debug_img, str(i), (cx-5, cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.circle(debug_img, (cx, cy), 5, (0, 255, 0), -1)

    cv2.imwrite(f"test_output/detected_contours_f{factor}.jpg", debug_img)
    print(f"  Saved to test_output/detected_contours_f{factor}.jpg")

    # Also try with lower thresholds (maybe crosses don't hit 254-255)
    for thresh in [240, 230, 220, 200]:
        mask_lower = cv2.inRange(res, np.array([thresh]), np.array([255]))
        cnts2, _ = cv2.findContours(mask_lower, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt_count = sum(1 for c in cnts2 if cv2.moments(c)["m00"] > 0)
        if cnt_count != len(cnt_dics):
            print(f"  Threshold {thresh}: {cnt_count} contours")

print("\nDone! Check test_output/ folder for debug images")
