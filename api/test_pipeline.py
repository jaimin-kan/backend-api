"""
Test script to isolate and diagnose pipeline issues.
Tests each step independently with your actual files AND synthetic data.
"""

import os
os.add_dll_directory(f'{os.getcwd()}\\openslide\\openslide-win64-20171122\\bin')

import cv2
import numpy as np
import openslide
from loguru import logger

# ============================================
# CONFIG - Your actual files
# ============================================
HE_PATH = r"C:\Users\Sreenesh.Reddy\Desktop\PrintMatch2\HE\D112227-056-012-RefScan-2026-02-04_16_29_27.svs"
TARGET_PATH = r"C:\Users\Sreenesh.Reddy\Desktop\PrintMatch2\5x\D112227-056-012-5XTargetScan-2026-02-09_12_00_42.svs"
JSON_PATH = r"C:\Users\Sreenesh.Reddy\Desktop\PrintMatch2\Json\D112227-056-012-RefScan-2026-02-04_16_29_27.Group._VR0_7_ClusterAll_toDECO.json"

os.makedirs("test_output", exist_ok=True)

def test_1_openslide_loading():
    """Test: Can OpenSlide open both SVS files?"""
    print("\n" + "="*60)
    print("TEST 1: OpenSlide file loading")
    print("="*60)

    for name, path in [("HE", HE_PATH), ("5x Target", TARGET_PATH)]:
        try:
            slide = openslide.OpenSlide(path)
            dims = slide.dimensions
            levels = slide.level_count
            print(f"  [{name}] OK - Dimensions: {dims}, Levels: {levels}")

            # Read a small thumbnail
            thumb = slide.get_thumbnail((500, 500))
            thumb_np = np.array(thumb.convert("RGB"))
            cv2.imwrite(f"test_output/{name.replace(' ', '_')}_thumbnail.jpg", cv2.cvtColor(thumb_np, cv2.COLOR_RGB2BGR))
            print(f"  [{name}] Saved thumbnail to test_output/")
            slide.close()
        except Exception as e:
            print(f"  [{name}] FAILED: {e}")

    return True

def test_2_json_loading():
    """Test: Can we load and parse the JSON?"""
    print("\n" + "="*60)
    print("TEST 2: JSON annotation loading")
    print("="*60)

    import pandas as pd
    try:
        df = pd.read_json(JSON_PATH)
        params = df['fileContainer']
        print(f"  JSON dimensions: w={params['Width']}, h={params['Height']}")
        print(f"  MicronPerPixels: {params['MicronPerPixels']}")

        rois = df['ROIContainer']['ROIs']
        print(f"  Number of ROIs: {len(rois)}")

        # Check dimensions match
        json_w = int(params['Width'])
        json_h = int(params['Height'])

        slide = openslide.OpenSlide(HE_PATH)
        svs_w, svs_h = slide.dimensions
        slide.close()

        print(f"\n  JSON size:  {json_w} x {json_h} (ratio: {json_w/json_h:.4f})")
        print(f"  HE SVS size: {svs_w} x {svs_h} (ratio: {svs_w/svs_h:.4f})")

        if abs(json_w/json_h - svs_w/svs_h) > 0.1:
            print(f"  WARNING: Aspect ratios don't match! JSON was made for a DIFFERENT scan.")
            print(f"  This is expected — JSON is from RefScan, SVS is the same RefScan but OpenSlide reports different dims.")
        else:
            print(f"  OK: Aspect ratios match.")

    except Exception as e:
        print(f"  FAILED: {e}")

def test_3_cross_detection_synthetic():
    """Test: Does cross detection work on a synthetic image with known crosses?"""
    print("\n" + "="*60)
    print("TEST 3: Cross detection on SYNTHETIC image")
    print("="*60)

    from cross_detection import cross_match_sgh as c_m

    # Create a white image with 4 black crosses (like fiducial markers)
    img = np.ones((1500, 2600, 3), dtype=np.uint8) * 220  # light gray background

    # Draw 4 crosses at known positions (simulating fiducial markers)
    # Layout: top-left, top-right, bottom-left, bottom-right
    cross_positions = [
        (400, 300),    # top-left
        (2200, 300),   # top-right
        (400, 1200),   # bottom-left
        (2200, 1200),  # bottom-right
    ]

    cross_size = 40
    cross_thickness = 8

    for (cx, cy) in cross_positions:
        # Vertical bar
        cv2.rectangle(img,
                      (cx - cross_thickness//2, cy - cross_size),
                      (cx + cross_thickness//2, cy + cross_size),
                      (0, 0, 0), -1)
        # Horizontal bar
        cv2.rectangle(img,
                      (cx - cross_size, cy - cross_thickness//2),
                      (cx + cross_size, cy + cross_thickness//2),
                      (0, 0, 0), -1)

    cv2.imwrite("test_output/synthetic_crosses.jpg", img)
    print(f"  Created synthetic image with 4 crosses")

    # Test cross detection
    try:
        result = c_m.get_crosses_extensive(img)
        if result is not None:
            print(f"  Cross detection: FOUND {len(result)} crosses!")
            for i, cross in enumerate(result):
                print(f"    Cross {i}: center={cross['center']}")
        else:
            print(f"  Cross detection: NO crosses found on synthetic image")
            print(f"  This means the cross detector expects a very specific cross pattern.")
    except Exception as e:
        print(f"  FAILED: {e}")

def test_4_cross_detection_real():
    """Test: Does cross detection find anything on the real slides?"""
    print("\n" + "="*60)
    print("TEST 4: Cross detection on REAL slide thumbnails")
    print("="*60)

    from cross_detection import cross_match_sgh as c_m

    for name, path in [("HE", HE_PATH), ("5x Target", TARGET_PATH)]:
        try:
            slide = openslide.OpenSlide(path)
            # Get a 1500px tall image (same as pipeline)
            w, h = slide.dimensions
            new_w = round(1500 * w / h)

            level = slide.get_best_level_for_downsample(h / 1500)
            img = slide.read_region((0, 0), level, slide.level_dimensions[level])
            img = img.convert("RGB").resize((new_w, 1500))
            img_np = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            slide.close()

            cv2.imwrite(f"test_output/{name.replace(' ', '_')}_for_cross_detect.jpg", img_np)
            print(f"  [{name}] Image shape: {img_np.shape}")

            result = c_m.get_crosses_extensive(img_np)
            if result is not None:
                print(f"  [{name}] FOUND {len(result)} crosses!")
                for i, cross in enumerate(result):
                    print(f"    Cross {i}: center={cross['center']}")
            else:
                print(f"  [{name}] NO crosses found — slides may not have fiducial markers")

        except Exception as e:
            print(f"  [{name}] FAILED: {e}")

def test_5_visual_check():
    """Save side-by-side comparison of both slides for visual inspection."""
    print("\n" + "="*60)
    print("TEST 5: Visual comparison (check test_output/ folder)")
    print("="*60)

    for name, path in [("HE", HE_PATH), ("5x Target", TARGET_PATH)]:
        try:
            slide = openslide.OpenSlide(path)
            thumb = slide.get_thumbnail((800, 800))
            thumb_np = np.array(thumb.convert("RGB"))
            cv2.imwrite(f"test_output/{name.replace(' ', '_')}_800px.jpg", cv2.cvtColor(thumb_np, cv2.COLOR_RGB2BGR))
            print(f"  [{name}] Saved 800px preview")
            slide.close()
        except Exception as e:
            print(f"  [{name}] FAILED: {e}")

    print(f"\n  Open test_output/ folder and visually check:")
    print(f"  1. Do the slides look like the same tissue?")
    print(f"  2. Are there cross/fiducial markers visible on the edges?")
    print(f"  3. Is the 5x scan rotated or flipped vs the HE?")


if __name__ == "__main__":
    print("PrintMatch Pipeline Diagnostic Tests")
    print("="*60)

    test_1_openslide_loading()
    test_2_json_loading()
    test_3_cross_detection_synthetic()
    test_4_cross_detection_real()
    test_5_visual_check()

    print("\n" + "="*60)
    print("ALL TESTS COMPLETE")
    print("Check test_output/ folder for visual inspection")
    print("="*60)
