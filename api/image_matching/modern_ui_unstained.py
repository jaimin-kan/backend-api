"""
Unstained Alignment Service — Per-tissue VALIS pipeline for stained-to-unstained (5x_no_stain) alignment.

Refactored from standalone scripts per_tissue_valis_align_v2.py + create_roi_overlay.py.

Pipeline:
1.  Load REF (40x H&E) and DECO (5x unstained) slide thumbnails
2.  Detect REF tissues via saturation thresholding
3.  Filter REF tissues to only those containing XML/JSON ROI annotations
4.  Two-pass REF-guided DECO detection with shape-aware matching
5.  Per-tissue VALIS registration (rigid + non-rigid) with quality gates
6.  Native non-rigid ROI point warping via VALIS warp_xy_from_to
7.  GeoJSON output of aligned ROI coordinates in DECO space
8.  Check image generation (ref overlay, deco overlay, side-by-side)
9.  Run manifest for UI compatibility
"""

import os
import sys
import gc
import csv
import json
import math
import time
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Any, Callable
from dataclasses import dataclass, field

from loguru import logger

import cv2
import numpy as np

import os as _os
# DLL paths are set up by seq_match.py before this module is imported, so nothing to do here.
try:
    import openslide
    OPENSLIDE_AVAILABLE = True
except ImportError:
    OPENSLIDE_AVAILABLE = False
    logger.warning("OpenSlide not available — SVS reading will fail")

from scipy.spatial.distance import cdist


def _fname(name: str, slide_id: Optional[str] = None) -> str:
    """Prefix *name* with ``{slide_id}_`` when a slide identifier is given."""
    if slide_id:
        return f"{slide_id}_{name}"
    return name


# ---------------------------------------------------------------------------
# libvips setup (needed for VALIS warp_slide)
# ---------------------------------------------------------------------------
_WORKSPACE_ROOT = Path(__file__).parent.parent.parent.parent  # quantumcyte/
_vips_bin = os.path.join(str(_WORKSPACE_ROOT), "vips-dev-8.18", "vips-dev-8.18", "bin")
if not os.path.isdir(_vips_bin):
    _vips_bin = r"C:\Users\kshit\OneDrive\Desktop\quantumcyte\vips-dev-8.18\vips-dev-8.18\bin"
if os.path.isdir(_vips_bin) and _vips_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _vips_bin + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_vips_bin)

try:
    from valis import registration, preprocessing, feature_matcher
    from valis.non_rigid_registrars import SimpleElastixWarper, OpticalFlowWarper
    from valis.preprocessing import Luminosity, BgColorDistance, OD
    from valis.micro_rigid_registrar import MicroRigidRegistrar
    VALIS_AVAILABLE = True
except ImportError:
    VALIS_AVAILABLE = False
    logger.warning("VALIS not available — per-tissue alignment will fail")

# Optional feature detectors — DeDoDe/DISK need torch + heavy deps.
# Fall back gracefully so the pipeline still works without them.
try:
    from valis.feature_detectors import DeDoDeFD
    DEDODE_AVAILABLE = True
except (ImportError, Exception):
    DeDoDeFD = None
    DEDODE_AVAILABLE = False
    logger.info("DeDoDe feature detector not available — will use fallback preprocessors")

try:
    from valis.feature_detectors import DiskFD
    DISK_AVAILABLE = True
except (ImportError, Exception):
    DiskFD = None
    DISK_AVAILABLE = False
    logger.info("DISK feature detector not available")


def _cleanup_gpu_memory():
    """Free GPU memory, run GC, and release heap back to OS."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except (ImportError, Exception):
        pass
    # Force Python's C runtime to release free heap pages back to the OS.
    # Without this, Python holds onto freed memory blocks and RSS grows
    # monotonically across tissues/runs until OOM.
    try:
        import ctypes
        ctypes.cdll.msvcrt.malloc_trim(0)  # type: ignore[attr-defined]
    except Exception:
        pass


def _log_memory(label: str = ""):
    """Log current process RSS for memory debugging."""
    try:
        import psutil
        proc = psutil.Process()
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        logger.info(f"  [MEM] {label}: {rss_mb:.0f} MB RSS")
    except ImportError:
        pass


def _cleanup_valis_registrar(registrar):
    """Aggressively free all memory held by a VALIS registrar."""
    if registrar is None:
        return
    try:
        # Clear slide objects (hold processed images, deformation fields, masks)
        if hasattr(registrar, 'slide_dict'):
            for slide in registrar.slide_dict.values():
                for attr in ('processed_img', 'rigid_reg_mask', 'non_rigid_reg_mask',
                             'bk_dxdy', 'fwd_dxdy', 'M', 'processed_img_f',
                             'aligned_slide_shape_rc', 'val_obj'):
                    if hasattr(slide, attr):
                        try:
                            setattr(slide, attr, None)
                        except Exception:
                            pass
            registrar.slide_dict.clear()
        # Clear any other large attributes
        for attr in ('images', 'masks', 'non_rigid_obj', 'rigid_obj'):
            if hasattr(registrar, attr):
                try:
                    setattr(registrar, attr, None)
                except Exception:
                    pass
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════
# VALIS custom preprocessor
# ═══════════════════════════════════════════════════════════════════════════

class CLAHEGrayProcessor(preprocessing.ImageProcesser if VALIS_AVAILABLE else object):
    """CLAHE + grayscale inversion for cross-modal registration.

    Works for both H&E and unstained slides by converting to a common
    grayscale representation where tissue appears bright.  Uses a
    permissive Otsu mask instead of entropy_mask to avoid failures on
    low-contrast or small crops.
    """

    def __init__(self, image, src_f, level, series, *args, **kwargs):
        super().__init__(image=image, src_f=src_f, level=level,
                         series=series, *args, **kwargs)

    def create_mask(self):
        from skimage import color, filters
        try:
            gray = color.rgb2gray(self.image)
            thresh = filters.threshold_otsu(gray)
            mask = ((gray < thresh) * 255).astype(np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            if mask.sum() == 0:
                return np.full(self.image.shape[:2], 255, dtype=np.uint8)
            return mask
        except Exception:
            return np.full(self.image.shape[:2], 255, dtype=np.uint8)

    def process_image(self, clip_limit=3.0, tile_size=8, *args, **kwargs):
        gray = cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=clip_limit,
                                tileGridSize=(tile_size, tile_size))
        enhanced = clahe.apply(gray)
        return 255 - enhanced


class SmoothedGradientProcessor(preprocessing.ImageProcesser if VALIS_AVAILABLE else object):
    """Smoothed gradient magnitude — structural but DISK-compatible.

    Unlike raw Sobel edges (too sparse for DISK), this applies a heavy
    Gaussian blur after gradient computation to produce a smooth
    intensity-like image that still encodes tissue structure.  DISK can
    find features on this because it looks like a soft density map.
    """

    def __init__(self, image, src_f, level, series, *args, **kwargs):
        super().__init__(image=image, src_f=src_f, level=level,
                         series=series, *args, **kwargs)

    def create_mask(self):
        from skimage import color, filters
        try:
            gray = color.rgb2gray(self.image)
            thresh = filters.threshold_otsu(gray)
            mask = ((gray < thresh) * 255).astype(np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            if mask.sum() == 0:
                return np.full(self.image.shape[:2], 255, dtype=np.uint8)
            return mask
        except Exception:
            return np.full(self.image.shape[:2], 255, dtype=np.uint8)

    def process_image(self, blur_ksize=3, *args, **kwargs):
        gray = cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
        sx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(sx ** 2 + sy ** 2)
        mag = np.clip(mag / (mag.max() + 1e-6) * 255, 0, 255).astype(np.uint8)
        # Heavy smoothing so result looks like a density map, not edges
        smoothed = cv2.GaussianBlur(mag, (15, 15), 0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(smoothed)


class CannyDilateProcessor(preprocessing.ImageProcesser if VALIS_AVAILABLE else object):
    """Canny edges -> dilate -> smooth -> CLAHE.

    Edge-based preprocessor that extracts tissue boundaries via Canny
    edge detection, dilates them to create a structural map, then smooths
    and contrast-enhances for feature detection compatibility.
    """

    def __init__(self, image, src_f, level, series, *args, **kwargs):
        super().__init__(image=image, src_f=src_f, level=level,
                         series=series, *args, **kwargs)

    def create_mask(self):
        from skimage import color, filters
        try:
            gray = color.rgb2gray(self.image)
            thresh = filters.threshold_otsu(gray)
            mask = ((gray < thresh) * 255).astype(np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            if mask.sum() == 0:
                return np.full(self.image.shape[:2], 255, dtype=np.uint8)
            return mask
        except Exception:
            return np.full(self.image.shape[:2], 255, dtype=np.uint8)

    def process_image(self, low_thresh=30, high_thresh=100,
                      dilate_size=11, *args, **kwargs):
        gray = cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, low_thresh, high_thresh)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (dilate_size, dilate_size))
        dilated = cv2.dilate(edges, kernel, iterations=2)
        smoothed = cv2.GaussianBlur(dilated, (15, 15), 0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(smoothed)


# ═══════════════════════════════════════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class TissueRegion:
    id: int
    contour: np.ndarray
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    area: float
    perimeter: float = 0.0
    circularity: float = 0.0
    aspect_ratio: float = 0.0
    solidity: float = 0.0
    extent: float = 0.0
    mean_intensity: float = 0.0
    std_intensity: float = 0.0
    hist_gray: Optional[np.ndarray] = None
    hist_hue: Optional[np.ndarray] = None
    mean_color: Optional[Tuple[float, float, float]] = None
    crop_rgb: Optional[np.ndarray] = None


# ═══════════════════════════════════════════════════════════════════════════
# Slide helpers
# ═══════════════════════════════════════════════════════════════════════════

def _get_thumbnail(slide_path: str, target_size: int = 2500
                   ) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    slide = openslide.OpenSlide(slide_path)
    dims = slide.dimensions
    scale = max(dims) / target_size
    thumb_size = (int(dims[0] / scale), int(dims[1] / scale))
    thumb = np.array(slide.get_thumbnail(thumb_size).convert("RGB"))
    actual_scale = dims[0] / thumb.shape[1]
    slide.close()
    return thumb, actual_scale, dims


def _load_slide_level(slide_path, target_level=None, max_pixels=50_000_000):
    """Load a slide at a specific pyramid level (or auto-select a safe one)."""
    slide = openslide.OpenSlide(str(slide_path))
    if target_level is not None and target_level < slide.level_count:
        level = target_level
    else:
        level = 1 if slide.level_count >= 2 else 0
        while level < slide.level_count - 1:
            w, h = slide.level_dimensions[level]
            if w * h <= max_pixels:
                break
            level += 1
    downsample = slide.level_downsamples[level]
    level_dims = slide.level_dimensions[level]
    full_dims = slide.dimensions
    img = np.array(slide.read_region((0, 0), level, level_dims).convert("RGB"))
    slide.close()
    return img, full_dims, level, downsample


# ═══════════════════════════════════════════════════════════════════════════
# Tissue feature computation
# ═══════════════════════════════════════════════════════════════════════════

def _compute_tissue_features(img: np.ndarray, contour: np.ndarray,
                             bbox: Tuple) -> Dict:
    x, y, w, h = bbox
    perimeter = cv2.arcLength(contour, True)
    area = cv2.contourArea(contour)
    circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
    aspect_ratio = float(w) / h if h > 0 else 1.0

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0
    extent = area / (w * h) if w * h > 0 else 0

    crop = img[y:y+h, x:x+w]
    if crop.size > 0:
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        mask = np.zeros((h, w), dtype=np.uint8)
        cnt_local = contour - np.array([x, y])
        cv2.drawContours(mask, [cnt_local], -1, 255, -1)
        pixels = gray_crop[mask > 0]
        mean_intensity = float(np.mean(pixels)) if len(pixels) > 0 else 0
        std_intensity = float(np.std(pixels)) if len(pixels) > 0 else 0
        mean_color = (
            tuple(float(np.mean(crop[:, :, c][mask > 0])) for c in range(3))
            if len(pixels) > 0 else (0, 0, 0)
        )
    else:
        mean_intensity = std_intensity = 0
        mean_color = (0, 0, 0)

    return {
        "perimeter": perimeter, "circularity": circularity,
        "aspect_ratio": aspect_ratio, "solidity": solidity,
        "extent": extent, "mean_intensity": mean_intensity,
        "std_intensity": std_intensity, "mean_color": mean_color,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Tissue detection — REF (saturation-based)
# ═══════════════════════════════════════════════════════════════════════════

def _detect_tissues_ref(img: np.ndarray) -> Tuple[np.ndarray, List[TissueRegion]]:
    """Pink-based REF tissue detection with pale-tissue expansion.

    1. Strong pink mask (H&E hue + saturation + value)
    2. "Not background" mask (anything darker or more colorful than white)
    3. Dilate pink to create reach zones, intersect with not-bg
    4. Morphological cleanup and contour extraction
    """
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Strong pink (H&E stained tissue)
    pink = (((hue >= 140) | (hue <= 10)) & (sat > 20) & (val > 100)
            ).astype(np.uint8) * 255

    # Not-background: anything slightly darker or more colorful than white
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    not_bg = ((gray < 210) & (val < 245)).astype(np.uint8) * 255

    # Dilate pink to bridge pale gaps within a single tissue
    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    pink_reach = cv2.dilate(pink, k_dilate)

    # Combine: not-bg pixels within reach of pink = tissue
    tissue_mask = cv2.bitwise_and(not_bg, pink_reach)

    # Close interior gaps, open to remove noise
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_CLOSE, k_close)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(tissue_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    # Very permissive: 0.002% of thumbnail — catches small tissue fragments
    # that may still contain annotated ROIs.
    min_area = h * w * 0.00002
    regions: List[TissueRegion] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        eps = 0.004 * cv2.arcLength(cnt, True)
        cnt = cv2.approxPolyDP(cnt, eps, True)
        bx, by, bw, bh = cv2.boundingRect(cnt)
        M = cv2.moments(cnt)
        cx = M["m10"] / M["m00"] if M["m00"] > 0 else bx + bw / 2
        cy = M["m01"] / M["m00"] if M["m00"] > 0 else by + bh / 2
        feats = _compute_tissue_features(img, cnt, (bx, by, bw, bh))
        regions.append(TissueRegion(
            id=len(regions), contour=cnt, bbox=(bx, by, bw, bh),
            centroid=(cx, cy), area=area, **feats))
    regions.sort(key=lambda r: r.area, reverse=True)
    for i, r in enumerate(regions):
        r.id = i
    logger.info(f"    REF pink detection: {len(regions)} tissues")
    return tissue_mask, regions


# ═══════════════════════════════════════════════════════════════════════════
# Zone optimization — split oversized, cluster small nearby tissues
# ═══════════════════════════════════════════════════════════════════════════

MAX_SIDE_FULLRES = 30000   # split tissues whose full-res bbox max side exceeds this
MIN_SIDE_FULLRES = 3000    # cluster tissues whose full-res bbox max side is below this
CLUSTER_GAP_FULLRES = 8000 # merge small tissues within this full-res distance
SPLIT_OVERLAP_FRAC = 0.15  # overlap fraction between split segments


def _bbox_distance(b1, b2):
    """Min gap between two (x, y, w, h) bboxes. 0 if they overlap."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    dx = max(0, max(x1, x2) - min(x1 + w1, x2 + w2))
    dy = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))
    return math.sqrt(dx * dx + dy * dy)


def _union_bbox(bboxes):
    """Union bounding box of a list of (x, y, w, h) bboxes."""
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[0] + b[2] for b in bboxes)
    y2 = max(b[1] + b[3] for b in bboxes)
    return (x1, y1, x2 - x1, y2 - y1)


def _extract_zone_contour(tissue_mask, bbox, img):
    """Extract the largest tissue contour within a bbox from the tissue mask."""
    bx, by, bw, bh = bbox
    h, w = tissue_mask.shape[:2]
    x1, y1 = max(0, bx), max(0, by)
    x2, y2 = min(w, bx + bw), min(h, by + bh)
    if x2 <= x1 or y2 <= y1:
        return None

    roi_mask = tissue_mask[y1:y2, x1:x2]
    cnts, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    # If multiple contours, build a dilated combined contour
    if len(cnts) > 1:
        combined_mask = np.zeros_like(roi_mask)
        cv2.drawContours(combined_mask, cnts, -1, 255, -1)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        combined_mask = cv2.dilate(combined_mask, k)
        hull_cnts, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if hull_cnts:
            cnt = max(hull_cnts, key=cv2.contourArea)
        else:
            cnt = max(cnts, key=cv2.contourArea)
    else:
        cnt = cnts[0]

    cnt = cnt + np.array([x1, y1])
    return cnt


def _optimize_registration_zones(
    regions: List[TissueRegion],
    tissue_mask: np.ndarray,
    thumb_scale: float,
    img: np.ndarray,
) -> List[TissueRegion]:
    """Post-process detected tissues into optimally-sized registration zones.

    - Split tissues whose full-res bbox max side > MAX_SIDE_FULLRES
    - Cluster nearby small tissues whose full-res bbox max side < MIN_SIDE_FULLRES
    - Extract contours from tissue_mask for each zone
    """
    if not regions:
        return regions

    max_side_thumb = MAX_SIDE_FULLRES / thumb_scale
    min_side_thumb = MIN_SIDE_FULLRES / thumb_scale
    cluster_gap_thumb = CLUSTER_GAP_FULLRES / thumb_scale

    zones = []       # (bbox_thumb, source_ids)
    to_cluster = []  # indices of small regions

    # Phase 1: split oversized, flag small, keep normal
    for r in regions:
        bx, by, bw, bh = r.bbox
        max_side = max(bw, bh)

        if max_side > max_side_thumb:
            # Split along major axis into n segments
            n_segs = max(2, math.ceil(max_side / max_side_thumb))
            overlap = int(max_side * SPLIT_OVERLAP_FRAC / n_segs)

            if bw >= bh:
                seg_w = math.ceil(bw / n_segs)
                for s in range(n_segs):
                    sx = bx + s * seg_w - (overlap if s > 0 else 0)
                    sw = seg_w + (overlap if s > 0 else 0) + (overlap if s < n_segs - 1 else 0)
                    # Also split each vertical strip horizontally (1 horizontal line)
                    h_overlap = int(bh * SPLIT_OVERLAP_FRAC / 2)
                    top_h = math.ceil(bh / 2) + h_overlap
                    bot_y = by + math.ceil(bh / 2) - h_overlap
                    bot_h = bh - math.ceil(bh / 2) + h_overlap
                    zones.append(((sx, by, sw, top_h), [r.id]))
                    zones.append(((sx, bot_y, sw, bot_h), [r.id]))
            else:
                seg_h = math.ceil(bh / n_segs)
                for s in range(n_segs):
                    sy = by + s * seg_h - (overlap if s > 0 else 0)
                    sh = seg_h + (overlap if s > 0 else 0) + (overlap if s < n_segs - 1 else 0)
                    # Also split each horizontal strip vertically (1 vertical line)
                    v_overlap = int(bw * SPLIT_OVERLAP_FRAC / 2)
                    left_w = math.ceil(bw / 2) + v_overlap
                    right_x = bx + math.ceil(bw / 2) - v_overlap
                    right_w = bw - math.ceil(bw / 2) + v_overlap
                    zones.append(((bx, sy, left_w, sh), [r.id]))
                    zones.append(((right_x, sy, right_w, sh), [r.id]))

            logger.info(f"    Zone opt: T{r.id} split into {n_segs}x2 grid "
                        f"(full-res max side ~{int(max_side * thumb_scale)})")

        elif max_side < min_side_thumb:
            to_cluster.append(r)
        else:
            # Normal-sized tissue: keep as-is (no splitting).
            # Splitting into narrow strips hurts cross-modal VALIS
            # alignment — each strip lacks enough features.
            zones.append(((bx, by, bw, bh), [r.id]))
            logger.info(f"    Zone opt: T{r.id} kept whole "
                        f"(full-res ~{int(bw * thumb_scale)}x"
                        f"{int(bh * thumb_scale)})")

    # Phase 2: cluster small tissues
    if to_cluster:
        groups = [[r] for r in to_cluster]
        changed = True
        while changed:
            changed = False
            for i in range(len(groups)):
                if groups[i] is None:
                    continue
                for j in range(i + 1, len(groups)):
                    if groups[j] is None:
                        continue
                    bb_i = _union_bbox([r.bbox for r in groups[i]])
                    bb_j = _union_bbox([r.bbox for r in groups[j]])
                    dist = _bbox_distance(bb_i, bb_j)
                    combined = _union_bbox([bb_i, bb_j])
                    comb_max_side = max(combined[2], combined[3])

                    if dist < cluster_gap_thumb and comb_max_side < max_side_thumb:
                        groups[i] = groups[i] + groups[j]
                        groups[j] = None
                        changed = True
            groups = [g for g in groups if g is not None]

        for grp in groups:
            ids = [r.id for r in grp]
            merged_bbox = _union_bbox([r.bbox for r in grp])
            zones.append((merged_bbox, ids))
            if len(grp) > 1:
                logger.info(f"    Zone opt: clustered T{ids} into one zone "
                            f"(full-res max side ~{int(max(merged_bbox[2], merged_bbox[3]) * thumb_scale)})")

    # Phase 3: extract contours from mask and build TissueRegion for each zone
    result = []
    for zone_bbox, src_ids in zones:
        cnt = _extract_zone_contour(tissue_mask, zone_bbox, img)
        if cnt is None or cv2.contourArea(cnt) < 10:
            continue

        bx, by, bw, bh = cv2.boundingRect(cnt)
        M = cv2.moments(cnt)
        cx = M["m10"] / M["m00"] if M["m00"] > 0 else bx + bw / 2
        cy = M["m01"] / M["m00"] if M["m00"] > 0 else by + bh / 2
        feats = _compute_tissue_features(img, cnt, (bx, by, bw, bh))
        result.append(TissueRegion(
            id=len(result), contour=cnt, bbox=(bx, by, bw, bh),
            centroid=(cx, cy), area=cv2.contourArea(cnt), **feats))

    result.sort(key=lambda r: r.area, reverse=True)
    for i, r in enumerate(result):
        r.id = i

    logger.info(f"    Zone opt: {len(regions)} raw -> {len(result)} zones "
                f"(max_side_fr={MAX_SIDE_FULLRES}, min_side_fr={MIN_SIDE_FULLRES})")
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Color conversion helpers
# ═══════════════════════════════════════════════════════════════════════════


def _gray_to_green(img_rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    tissue_intensity = cv2.normalize(255 - gray, None, 0, 255, cv2.NORM_MINMAX)
    new_hsv = hsv.copy()
    tissue_mask = (tissue_intensity > 20) & (sat < 30) & (val > 50)
    boosted = np.clip(tissue_intensity * 2.0, 0, 255).astype(np.uint8)
    new_hsv[tissue_mask, 0] = 60
    new_hsv[tissue_mask, 1] = boosted[tissue_mask]
    new_hsv[tissue_mask, 2] = np.clip(
        val[tissue_mask].astype(np.float32) * 1.1, 0, 255).astype(np.uint8)
    return cv2.cvtColor(new_hsv, cv2.COLOR_HSV2RGB)


# ═══════════════════════════════════════════════════════════════════════════
# REF-guided DECO mapping — warp REF contours via global H (no independent
# detection on DECO).  Each REF tissue contour is projected to DECO space
# using the global VALIS alignment, producing a 1-to-1 mapping.
# ═══════════════════════════════════════════════════════════════════════════

def _detect_deco_guided_by_ref(
    ref_regions, ref_thumb_dims, deco_thumb, deco_thumb_dims,
    anchor_H=None, ref_scale=1.0, deco_scale=1.0,
    global_pass_result=None,
    aggressive=False, skip_ids=None,
) -> List[Tuple]:
    ref_w, ref_h = ref_thumb_dims
    deco_w, deco_h = deco_thumb_dims
    sx, sy = deco_w / ref_w, deco_h / ref_h
    if skip_ids is None:
        skip_ids = set()

    mode = "warped_ref_contour"
    logger.info(f"    REF-guided DECO mapping ({mode}): projecting "
                f"{len(ref_regions)} REF tissues to DECO via global H")

    matches = []

    for ref_r in ref_regions:
        if ref_r.id in skip_ids:
            continue

        # ── Warp the full REF contour to DECO thumbnail space ────────
        rc = ref_r.contour.copy().astype(np.float64)
        pts_f = rc.reshape(-1, 2) * ref_scale  # to full-res coords

        proj_full = _warp_points_with_global_pass(
            pts_f, global_pass_result, ref_scale, deco_scale)
        if proj_full is not None and np.isfinite(proj_full).all():
            ref_cnt_deco = (proj_full / deco_scale).astype(np.int32).reshape(-1, 1, 2)
        elif anchor_H is not None:
            ones = np.ones((rc.shape[0], 1, 1))
            pts_h = np.concatenate([pts_f.reshape(-1, 1, 2), ones], axis=2)
            proj2 = np.einsum("ij,nkj->nki", anchor_H, pts_h)
            ref_cnt_deco = (proj2[:, :, :2] / deco_scale).astype(np.int32)
        else:
            # Fallback: simple scale mapping
            ref_cnt_deco = rc.copy()
            ref_cnt_deco[:, :, 0] *= sx
            ref_cnt_deco[:, :, 1] *= sy
            ref_cnt_deco = ref_cnt_deco.astype(np.int32)

        pa = cv2.contourArea(ref_cnt_deco)
        if pa < 100:
            logger.warning(f"      REF T{ref_r.id}: projected contour area "
                           f"too small ({pa:.0f}), skipping")
            continue

        pbx, pby, pbw, pbh = cv2.boundingRect(ref_cnt_deco)
        pmom = cv2.moments(ref_cnt_deco)
        pcx = (pmom["m10"] / pmom["m00"]
               if pmom["m00"] > 0 else pbx + pbw / 2)
        pcy = (pmom["m01"] / pmom["m00"]
               if pmom["m00"] > 0 else pby + pbh / 2)
        pf = _compute_tissue_features(
            deco_thumb, ref_cnt_deco, (pbx, pby, pbw, pbh))

        deco_region = TissueRegion(
            id=ref_r.id,  # same ID as REF — 1-to-1 mapping
            contour=ref_cnt_deco,
            bbox=(pbx, pby, pbw, pbh),
            centroid=(pcx, pcy),
            area=pa, **pf)

        score = 1.0  # direct projection, no matching needed
        matches.append((ref_r, deco_region, score,
                        {"method": mode, "candidates": 1,
                         "aggressive": False,
                         "used_ref_contour": True}))
        logger.info(f"      REF T{ref_r.id} -> DECO T{ref_r.id} "
                    f"(projected, area={pa:.0f})")

    logger.info(f"    REF-guided mapping: {len(matches)} tissues projected")
    return matches


# ═══════════════════════════════════════════════════════════════════════════
# Global VALIS alignment (full thumbnail -> M_ref2deco)
# ═══════════════════════════════════════════════════════════════════════════

GLOBAL_PASS1_MAX_DIM = 1024
GLOBAL_PASS2_MAX_DIM = 2048
GLOBAL_PASS2_PADDING_FRAC = 0.30


def _json_safe_float(v):
    if v is None:
        return None
    try:
        vf = float(v)
    except Exception:
        return None
    return vf if np.isfinite(vf) else None


def _score_global_valis_metrics(metrics: Dict[str, Any]) -> Optional[float]:
    """Lower is better. Prefer rigid_D because anchor_H is a rigid/global map."""
    rigid_d = _json_safe_float(metrics.get("rigid_D"))
    if rigid_d and rigid_d > 0:
        return rigid_d
    orig_d = _json_safe_float(metrics.get("original_D"))
    if orig_d and orig_d > 0:
        return orig_d
    return None


def _should_use_nonrigid_metrics(metrics: Dict[str, Any]) -> bool:
    best_method = metrics.get("best_method")
    rigid_d = _json_safe_float(metrics.get("rigid_D"))
    non_rigid_d = _json_safe_float(metrics.get("non_rigid_D"))
    return (
        best_method == "non_rigid"
        and non_rigid_d is not None and non_rigid_d > 0
        and rigid_d is not None and non_rigid_d <= rigid_d * 1.5
    )


def _bbox_from_points(points: np.ndarray, img_w: int, img_h: int,
                      padding_frac: float = 0.0) -> Optional[Tuple[int, int, int, int]]:
    if points is None:
        return None
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.size == 0:
        return None
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        return None
    x1 = float(np.min(pts[:, 0]))
    y1 = float(np.min(pts[:, 1]))
    x2 = float(np.max(pts[:, 0]))
    y2 = float(np.max(pts[:, 1]))
    pad_x = (x2 - x1) * padding_frac
    pad_y = (y2 - y1) * padding_frac
    x1 = max(0, int(math.floor(x1 - pad_x)))
    y1 = max(0, int(math.floor(y1 - pad_y)))
    x2 = min(img_w, int(math.ceil(x2 + pad_x)))
    y2 = min(img_h, int(math.ceil(y2 + pad_y)))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


def _crop_thumb_array(img: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = bbox
    return img[y:y + h, x:x + w].copy()


def _translate_local_anchor_to_global(anchor_local: np.ndarray,
                                      ref_full_offset: Tuple[float, float],
                                      deco_full_offset: Tuple[float, float]) -> np.ndarray:
    t_ref_to_local = np.array([
        [1.0, 0.0, -float(ref_full_offset[0])],
        [0.0, 1.0, -float(ref_full_offset[1])],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    t_local_to_deco_global = np.array([
        [1.0, 0.0, float(deco_full_offset[0])],
        [0.0, 1.0, float(deco_full_offset[1])],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return t_local_to_deco_global @ anchor_local @ t_ref_to_local


def _promote_global_valis_artifacts(pass_dir: Path, valis_out_dir: Path, input_dir_name: str):
    run_dir = valis_out_dir / input_dir_name
    overlaps_dir = run_dir / "overlaps"
    data_dir = run_dir / "data"
    artifact_map = {
        data_dir / f"{input_dir_name}_summary.csv": pass_dir / "summary.csv",
        overlaps_dir / f"{input_dir_name}_original_overlap.png": pass_dir / "original_overlap.png",
        overlaps_dir / f"{input_dir_name}_rigid_overlap.png": pass_dir / "rigid_overlap.png",
        overlaps_dir / f"{input_dir_name}_non_rigid_overlap.png": pass_dir / "non_rigid_overlap.png",
        overlaps_dir / f"{input_dir_name}_non_rigid_mask.png": pass_dir / "non_rigid_mask.png",
    }
    for src, dst in artifact_map.items():
        try:
            if src.exists():
                shutil.copy2(src, dst)
        except Exception as e:
            logger.warning(f"  Global VALIS: could not copy {src.name}: {e}")


def _global_result_for_json(result: Dict[str, Any]) -> Dict[str, Any]:
    data = {
        "success": bool(result.get("success", False)),
        "pass_name": result.get("pass_name"),
        "metrics": result.get("metrics", {}),
        "score": _json_safe_float(result.get("score")),
        "crop_box_thumb": result.get("crop_box_thumb"),
        "ref_full_offset": result.get("ref_full_offset"),
        "deco_full_offset": result.get("deco_full_offset"),
        "processed_ref_shape": result.get("processed_ref_shape"),
        "processed_deco_shape": result.get("processed_deco_shape"),
        "selected": bool(result.get("selected", False)),
    }
    anchor_h = result.get("anchor_H")
    if anchor_h is not None:
        data["anchor_H"] = np.asarray(anchor_h, dtype=np.float64).tolist()
    anchor_local = result.get("anchor_H_local")
    if anchor_local is not None:
        data["anchor_H_local"] = np.asarray(anchor_local, dtype=np.float64).tolist()
    if result.get("error"):
        data["error"] = str(result["error"])
    return data


def _warp_points_with_global_pass(points_full: np.ndarray,
                                  global_pass_result: Optional[Dict[str, Any]],
                                  ref_scale: float,
                                  deco_scale: float) -> Optional[np.ndarray]:
    """Project full-res REF points to full-res DECO using the selected global VALIS pass."""
    if not global_pass_result:
        return None

    ref_slide = global_pass_result.get("ref_slide_obj")
    deco_slide = global_pass_result.get("deco_slide_obj")
    if ref_slide is None or deco_slide is None:
        return None

    crop_box = global_pass_result.get("crop_box_thumb") or {}
    ref_crop_box = crop_box.get("ref") if isinstance(crop_box, dict) else None
    deco_crop_box = crop_box.get("deco") if isinstance(crop_box, dict) else None
    if ref_crop_box is None:
        ref_crop_box = [0, 0, 0, 0]
    if deco_crop_box is None:
        deco_crop_box = [0, 0, 0, 0]

    pts_full = np.asarray(points_full, dtype=np.float64).reshape(-1, 2)
    if len(pts_full) == 0:
        return None

    src_crop = np.column_stack([
        pts_full[:, 0] / ref_scale - float(ref_crop_box[0]),
        pts_full[:, 1] / ref_scale - float(ref_crop_box[1]),
    ])

    use_nr = _should_use_nonrigid_metrics(global_pass_result.get("metrics", {}))
    try:
        dst_crop = ref_slide.warp_xy_from_to(src_crop, deco_slide, non_rigid=use_nr)
        dst_crop = np.asarray(dst_crop, dtype=np.float64).reshape(-1, 2)
        valid = np.isfinite(dst_crop).all(axis=1)
        if not np.any(valid):
            return None
        out = np.full((len(pts_full), 2), np.nan, dtype=np.float64)
        out[valid] = np.column_stack([
            (dst_crop[valid, 0] + float(deco_crop_box[0])) * deco_scale,
            (dst_crop[valid, 1] + float(deco_crop_box[1])) * deco_scale,
        ])
        return out
    except Exception as e:
        logger.warning(f"  Global VALIS point warp failed: {e}")
        return None


def _run_global_valis_pass(ref_thumb, deco_thumb, output_dir,
                           ref_scale, deco_scale, pass_name,
                           ref_full_offset=(0.0, 0.0),
                           deco_full_offset=(0.0, 0.0),
                           crop_box_thumb=None,
                           max_dim=GLOBAL_PASS1_MAX_DIM,
                           bf_cls=None, bf_kwargs=None):
    """Run one global VALIS pass and persist its debug artifacts."""
    pass_dir = Path(output_dir) / pass_name
    if pass_dir.exists():
        shutil.rmtree(pass_dir)
    pass_dir.mkdir(parents=True, exist_ok=True)

    valis_in_dir = pass_dir / "valis_input"
    valis_out_dir = pass_dir / "valis_results"
    valis_in_dir.mkdir(parents=True, exist_ok=True)
    valis_out_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(valis_in_dir / "01_ref.png"),
                cv2.cvtColor(ref_thumb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(valis_in_dir / "02_deco.png"),
                cv2.cvtColor(deco_thumb, cv2.COLOR_RGB2BGR))

    if bf_cls is None:
        bf_cls = CLAHEGrayProcessor
    if bf_kwargs is None:
        bf_kwargs = {"clip_limit": 3.0, "tile_size": 8}

    result = {
        "success": False,
        "pass_name": pass_name,
        "anchor_H": None,
        "anchor_H_local": None,
        "metrics": {},
        "score": None,
        "crop_box_thumb": crop_box_thumb,
        "ref_full_offset": [float(ref_full_offset[0]), float(ref_full_offset[1])],
        "deco_full_offset": [float(deco_full_offset[0]), float(deco_full_offset[1])],
        "processed_ref_shape": None,
        "processed_deco_shape": None,
    }

    try:
        reg = registration.Valis(
            str(valis_in_dir), str(valis_out_dir),
            max_processed_image_dim_px=max_dim,
            max_non_rigid_registration_dim_px=max_dim,
            create_masks=True, imgs_ordered=True,
            reference_img_f="01_ref.png", align_to_reference=True,
        )
        reg.register(
            brightfield_processing_cls=bf_cls,
            brightfield_processing_kwargs=bf_kwargs,
        )

        summary_csv = (valis_out_dir / valis_in_dir.name / "data" /
                       f"{valis_in_dir.name}_summary.csv")
        metrics = _read_valis_metrics(summary_csv)
        result["metrics"] = metrics
        result["score"] = _score_global_valis_metrics(metrics)

        slides = list(reg.slide_dict.values())
        if len(slides) < 2:
            logger.warning(f"  {pass_name}: fewer than 2 slides")
            return result
        ref_sl, deco_sl = slides[0], slides[1]
        result["ref_slide_obj"] = ref_sl
        result["deco_slide_obj"] = deco_sl

        ref_m = ref_sl.M
        deco_m = deco_sl.M
        m_ref2deco_proc = deco_m @ np.linalg.inv(ref_m)

        rth, rtw = ref_thumb.shape[:2]
        dth, dtw = deco_thumb.shape[:2]
        ref_ph, ref_pw = ref_sl.processed_img.shape[:2]
        deco_ph, deco_pw = deco_sl.processed_img.shape[:2]
        result["processed_ref_shape"] = [int(ref_ph), int(ref_pw)]
        result["processed_deco_shape"] = [int(deco_ph), int(deco_pw)]

        logger.info(f"  {pass_name}: REF thumb={rtw}x{rth}, proc={ref_pw}x{ref_ph}")
        logger.info(f"  {pass_name}: DECO thumb={dtw}x{dth}, proc={deco_pw}x{deco_ph}")

        s_ref_full_inv = np.diag([1.0 / ref_scale, 1.0 / ref_scale, 1.0])
        s_ref_to_proc = np.diag([ref_pw / rtw, ref_ph / rth, 1.0])
        s_deco_from_proc = np.diag([dtw / deco_pw, dth / deco_ph, 1.0])
        s_deco_full = np.diag([deco_scale, deco_scale, 1.0])

        anchor_local = (s_deco_full @ s_deco_from_proc @ m_ref2deco_proc
                        @ s_ref_to_proc @ s_ref_full_inv)
        anchor_global = _translate_local_anchor_to_global(
            anchor_local, ref_full_offset, deco_full_offset)

        result["anchor_H_local"] = anchor_local
        result["anchor_H"] = anchor_global
        result["success"] = True

        logger.info(f"  {pass_name}: anchor_H established")
        logger.info(f"    H diag=({anchor_global[0,0]:.4f}, {anchor_global[1,1]:.4f}), "
                    f"tx={anchor_global[0,2]:.0f}, ty={anchor_global[1,2]:.0f}")
        return result

    except Exception as e:
        result["error"] = str(e)
        logger.warning(f"  {pass_name} failed: {e}")
        return result
    finally:
        try:
            _promote_global_valis_artifacts(pass_dir, valis_out_dir, valis_in_dir.name)
        except Exception as e:
            logger.warning(f"  {pass_name}: failed to promote artifacts: {e}")
        try:
            with open(pass_dir / "pass_summary.json", "w", encoding="utf-8") as f:
                json.dump(_global_result_for_json(result), f, indent=2)
        except Exception as e:
            logger.warning(f"  {pass_name}: failed to write summary json: {e}")
        _cleanup_gpu_memory()


def _build_global_pass2_crop(anchor_H: np.ndarray,
                             ref_regions: List[Any],
                             all_rois_full: List[Dict[str, Any]],
                             ref_scale: float,
                             deco_scale: float,
                             ref_thumb_shape: Tuple[int, int, int],
                             deco_thumb_shape: Tuple[int, int, int],
                             padding_frac: float = GLOBAL_PASS2_PADDING_FRAC
                             ) -> Optional[Dict[str, Any]]:
    ref_h, ref_w = ref_thumb_shape[:2]
    deco_h, deco_w = deco_thumb_shape[:2]

    ref_thumb_pts = []
    ref_full_pts = []

    for ref_r in ref_regions:
        rx, ry, rw, rh = ref_r.bbox
        ref_thumb_pts.extend([
            [rx, ry],
            [rx + rw, ry],
            [rx + rw, ry + rh],
            [rx, ry + rh],
        ])
        ref_full_pts.extend([
            [rx * ref_scale, ry * ref_scale],
            [(rx + rw) * ref_scale, ry * ref_scale],
            [(rx + rw) * ref_scale, (ry + rh) * ref_scale],
            [rx * ref_scale, (ry + rh) * ref_scale],
        ])

    for roi in all_rois_full:
        coords = np.asarray(roi.get("coords", []), dtype=np.float64).reshape(-1, 2)
        if coords.size == 0:
            continue
        ref_full_pts.extend(coords.tolist())
        ref_thumb_pts.extend((coords / ref_scale).tolist())

    if not ref_full_pts or not ref_thumb_pts:
        return None

    ref_bbox_thumb = _bbox_from_points(np.array(ref_thumb_pts), ref_w, ref_h,
                                       padding_frac=padding_frac)
    if ref_bbox_thumb is None:
        return None

    ref_full_arr = np.asarray(ref_full_pts, dtype=np.float64)
    ones = np.ones((ref_full_arr.shape[0], 1), dtype=np.float64)
    deco_proj_full = (anchor_H @ np.hstack([ref_full_arr, ones]).T).T[:, :2]
    deco_proj_thumb = deco_proj_full / deco_scale
    deco_bbox_thumb = _bbox_from_points(deco_proj_thumb, deco_w, deco_h,
                                        padding_frac=padding_frac)
    if deco_bbox_thumb is None:
        return None

    return {
        "ref_bbox_thumb": list(map(int, ref_bbox_thumb)),
        "deco_bbox_thumb": list(map(int, deco_bbox_thumb)),
        "ref_full_offset": [
            float(ref_bbox_thumb[0] * ref_scale),
            float(ref_bbox_thumb[1] * ref_scale),
        ],
        "deco_full_offset": [
            float(deco_bbox_thumb[0] * deco_scale),
            float(deco_bbox_thumb[1] * deco_scale),
        ],
        "padding_frac": float(padding_frac),
    }


def _run_global_valis_alignment_with_refinement(ref_thumb, deco_thumb, output_dir,
                                                ref_scale, deco_scale,
                                                ref_regions, all_rois_full,
                                                bf_cls=None, bf_kwargs=None):
    """Run global pass 1 on full thumbnails, then pass 2 on a padded ROI/tissue crop."""
    pass1 = _run_global_valis_pass(
        ref_thumb, deco_thumb, output_dir,
        ref_scale, deco_scale,
        pass_name="global_valis_pass1",
        max_dim=GLOBAL_PASS1_MAX_DIM,
        bf_cls=bf_cls, bf_kwargs=bf_kwargs,
    )

    selected = pass1
    selected_pass = "pass1"
    pass2 = None
    pass2_crop = None

    if pass1.get("anchor_H") is not None:
        pass2_crop = _build_global_pass2_crop(
            pass1["anchor_H"], ref_regions, all_rois_full,
            ref_scale, deco_scale, ref_thumb.shape, deco_thumb.shape,
            padding_frac=GLOBAL_PASS2_PADDING_FRAC,
        )
        if pass2_crop is not None:
            ref_crop = _crop_thumb_array(ref_thumb, tuple(pass2_crop["ref_bbox_thumb"]))
            deco_crop = _crop_thumb_array(deco_thumb, tuple(pass2_crop["deco_bbox_thumb"]))
            pass2 = _run_global_valis_pass(
                ref_crop, deco_crop, output_dir,
                ref_scale, deco_scale,
                pass_name="global_valis_pass2",
                ref_full_offset=tuple(pass2_crop["ref_full_offset"]),
                deco_full_offset=tuple(pass2_crop["deco_full_offset"]),
                crop_box_thumb={
                    "ref": pass2_crop["ref_bbox_thumb"],
                    "deco": pass2_crop["deco_bbox_thumb"],
                    "padding_frac": pass2_crop["padding_frac"],
                },
                max_dim=GLOBAL_PASS2_MAX_DIM,
                bf_cls=bf_cls, bf_kwargs=bf_kwargs,
            )
            if pass2.get("anchor_H") is not None:
                # Validate pass2 anchor_H before selecting:
                # 1) Must have isotropic scaling (sx ≈ sy)
                # 2) Must have better score than pass1
                _H2 = np.asarray(pass2["anchor_H"], dtype=np.float64)
                _sx2 = np.sqrt(_H2[0, 0] ** 2 + _H2[1, 0] ** 2)
                _sy2 = np.sqrt(_H2[0, 1] ** 2 + _H2[1, 1] ** 2)
                _iso_ratio = _sx2 / _sy2 if _sy2 > 0 else 999
                _score1 = pass1.get("score", float("inf"))
                _score2 = pass2.get("score", float("inf"))
                if 0.7 < _iso_ratio < 1.3 and _score2 < _score1:
                    selected = pass2
                    selected_pass = "pass2"
                    logger.info(
                        f"  Global: pass2 selected (score {_score2:.2f} < "
                        f"{_score1:.2f}, iso={_iso_ratio:.3f})")
                else:
                    logger.warning(
                        f"  Global: pass2 REJECTED — "
                        f"iso_ratio={_iso_ratio:.3f} "
                        f"(need 0.7-1.3), score2={_score2:.2f} "
                        f"score1={_score1:.2f}. Keeping pass1.")
                    pass2["selected"] = False

    pass1["selected"] = selected_pass == "pass1"
    if pass2 is not None:
        pass2["selected"] = selected_pass == "pass2"

    summary = {
        "selected_pass": selected_pass,
        "pass1": _global_result_for_json(pass1),
        "pass2": _global_result_for_json(pass2) if pass2 is not None else None,
        "pass2_crop": pass2_crop,
    }
    with open(Path(output_dir) / "global_valis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "anchor_H": selected.get("anchor_H"),
        "selected_pass": selected_pass,
        "pass1": pass1,
        "pass2": pass2,
        "pass2_crop": pass2_crop,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Visualization helpers
# ═══════════════════════════════════════════════════════════════════════════

def _create_match_visualization(ref_img, deco_img, ref_regions, deco_regions,
                                matches, output_path):
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
              (255, 0, 255), (0, 255, 255), (128, 0, 255), (255, 128, 0),
              (0, 128, 255), (128, 255, 0), (255, 0, 128), (0, 255, 128)]
    ref_vis, deco_vis = ref_img.copy(), deco_img.copy()
    for i, (ref_r, deco_r, score, _) in enumerate(matches):
        c = colors[i % len(colors)]
        cv2.drawContours(ref_vis, [ref_r.contour], -1, c, 2)
        cx, cy = int(ref_r.centroid[0]), int(ref_r.centroid[1])
        cv2.putText(ref_vis, f"M{i}", (cx - 15, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(ref_vis, f"M{i}", (cx - 15, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        cv2.drawContours(deco_vis, [deco_r.contour], -1, c, 2)
        cx, cy = int(deco_r.centroid[0]), int(deco_r.centroid[1])
        cv2.putText(deco_vis, f"M{i}", (cx - 15, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(deco_vis, f"M{i}", (cx - 15, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    th = min(ref_vis.shape[0], deco_vis.shape[0])
    rs = th / ref_vis.shape[0]
    ds = th / deco_vis.shape[0]
    combined = np.hstack([
        cv2.resize(ref_vis, None, fx=rs, fy=rs),
        cv2.resize(deco_vis, None, fx=ds, fy=ds),
    ])
    cv2.imwrite(str(output_path), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))


# ═══════════════════════════════════════════════════════════════════════════
# Cropping and overlay utilities
# ═══════════════════════════════════════════════════════════════════════════

def _crop_tissue(slide_path: str, bbox: Tuple, thumb_scale: float,
                 padding_pct: float = 0.15,
                 max_crop_dim: int = 3000) -> Tuple[np.ndarray, Dict]:
    slide = openslide.OpenSlide(slide_path)
    slide_w, slide_h = slide.dimensions
    x, y, w, h = bbox
    if max(w, h) < 150:
        padding_pct = max(padding_pct, 0.30)
    pad_w, pad_h = int(round(w * padding_pct)), int(round(h * padding_pct))
    full_x = max(0, int(round((x - pad_w) * thumb_scale)))
    full_y = max(0, int(round((y - pad_h) * thumb_scale)))
    full_w = int(round((w + 2 * pad_w) * thumb_scale))
    full_h = int(round((h + 2 * pad_h) * thumb_scale))
    full_w = min(full_w, slide_w - full_x)
    full_h = min(full_h, slide_h - full_y)

    level = 0
    for lvl in range(slide.level_count):
        ds = slide.level_downsamples[lvl]
        if max(full_w / ds, full_h / ds) < max_crop_dim:
            level = lvl
            break
    downsample = slide.level_downsamples[level]
    crop_w, crop_h = int(round(full_w / downsample)), int(round(full_h / downsample))
    region = slide.read_region((full_x, full_y), level, (crop_w, crop_h))
    crop = np.array(region.convert("RGB"))
    slide.close()
    actual_full_w = int(round(crop_w * downsample))
    actual_full_h = int(round(crop_h * downsample))
    return crop, {
        "full_origin": (full_x, full_y),
        "full_size": (actual_full_w, actual_full_h),
        "crop_size": (crop_w, crop_h), "level": level,
        "downsample": downsample,
    }


def _adaptive_valis_resolution(ref_crop, deco_crop, requested_max=2048):
    """Cap VALIS processing resolution to actual crop size to avoid
    upsampling noise that confuses feature matching."""
    actual_max = max(max(ref_crop.shape[:2]), max(deco_crop.shape[:2]))
    return min(actual_max, requested_max)


def _equalize_crop_pair(ref_crop: np.ndarray, deco_crop: np.ndarray,
                        deco_crop_info: Dict,
                        ratio_threshold: float = 1.3
                        ) -> Tuple[np.ndarray, Dict]:
    """Resize DECO crop to match REF crop when their max dimensions differ
    significantly.  Adjusts ``deco_crop_info`` so that downstream coordinate
    transforms (``_compute_ref_to_deco_H``) stay correct."""
    ref_max = max(ref_crop.shape[:2])
    deco_max = max(deco_crop.shape[:2])
    if deco_max <= 0:
        return deco_crop, deco_crop_info
    ratio = ref_max / deco_max
    if ratio < ratio_threshold:
        return deco_crop, deco_crop_info

    scale_f = ref_max / deco_max
    new_w = int(round(deco_crop.shape[1] * scale_f))
    new_h = int(round(deco_crop.shape[0] * scale_f))
    interp = cv2.INTER_LANCZOS4 if scale_f > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(deco_crop, (new_w, new_h), interpolation=interp)

    # Light unsharp mask after large upscale to restore edge definition
    if scale_f > 2.0:
        blurred = cv2.GaussianBlur(resized, (0, 0), sigmaX=1.0)
        resized = cv2.addWeighted(resized, 1.3, blurred, -0.3, 0)

    updated_info = dict(deco_crop_info)
    updated_info["crop_size"] = (new_w, new_h)
    updated_info["downsample"] = deco_crop_info["downsample"] / scale_f
    logger.info(
        f"    DECO crop resized: {deco_crop.shape[1]}x{deco_crop.shape[0]}"
        f" -> {new_w}x{new_h} (scale={scale_f:.2f}x, interp={'lanczos4' if scale_f > 1 else 'area'})")
    return resized, updated_info


def _create_checker_overlay(img1, img2, block_size=50):
    h, w = img1.shape[:2]
    if img2.shape[:2] != (h, w):
        img2 = cv2.resize(img2, (w, h))
    result = np.zeros_like(img1)
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            bh2 = min(block_size, h - i)
            bw2 = min(block_size, w - j)
            src = img1 if ((i // block_size) + (j // block_size)) % 2 == 0 else img2
            result[i:i+bh2, j:j+bw2] = src[i:i+bh2, j:j+bw2]
    return result


# ═══════════════════════════════════════════════════════════════════════════
# VALIS metric reading
# ═══════════════════════════════════════════════════════════════════════════

def _read_valis_metrics(summary_csv_path: Path) -> Dict:
    metrics = {
        "original_D": None, "rigid_D": None, "non_rigid_D": None,
        "rigid_improves": False, "non_rigid_improves": False,
        "best_method": "original",
    }
    if not summary_csv_path.exists():
        return metrics
    try:
        with open(summary_csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row.get("to"):
                    continue
                oD = float(row.get("original_D", 0) or 0)
                rD = float(row.get("rigid_D", 0) or 0)
                nD = float(row.get("non_rigid_D", 0) or 0)
                metrics.update({"original_D": oD, "rigid_D": rD, "non_rigid_D": nD})
                metrics["rigid_improves"] = rD < oD
                metrics["non_rigid_improves"] = nD > 0 and nD < rD
                # Non-rigid must ACTUALLY improve over rigid (within 2% tolerance)
                if nD > 0 and nD <= rD * 1.02:
                    metrics["best_method"] = "non_rigid"
                elif rD < oD:
                    metrics["best_method"] = "rigid"
                break
    except Exception as e:
        logger.warning(f"    Failed to read VALIS metrics: {e}")
    return metrics


# ═══════════════════════════════════════════════════════════════════════════
# Multi-preprocessor trial selection
# ═══════════════════════════════════════════════════════════════════════════

def _make_warper(warper_type="simpleelastix", cross_modal=False):
    """Create a non-rigid warper instance by name.
    For cross-modal (H&E vs unstained), prefer OpticalFlowWarper which uses
    dense intensity matching rather than SIFT keypoints."""
    if warper_type == "opticalflow" or cross_modal:
        return OpticalFlowWarper()
    return SimpleElastixWarper(ammi_weight=0.25, bending_penalty_weight=0.5)


def _run_registration_trials(valis_dir, parent_dir, pp_candidates,
                              max_dim=2048, max_nr_dim=None,
                              warper_type="simpleelastix",
                              cross_modal=False,
                              ref_crop=None, deco_crop=None,
                              early_exit_threshold=10.0):
    """Try each strategy in order and return (registrar, metrics, results_dir, name)
    for the best one.  Returns None if all fail.

    Each entry in pp_candidates is a tuple:
      3-tuple: (name, pp_cls, pp_kwargs)
      4-tuple: (name, pp_cls, pp_kwargs, processor_dict)
      5-tuple: (name, pp_cls, pp_kwargs, processor_dict, extra_valis_kwargs)

    extra_valis_kwargs is a dict of additional Valis constructor params,
    e.g. {"feature_detector_cls": DeDoDeFD(), "micro_rigid_registrar_cls": MicroRigidRegistrar}.

    Early exit: if a trial achieves nrD < early_exit_threshold, it wins
    immediately and remaining trials are skipped.

    When rigid registration worsens alignment for a trial, automatically
    re-tries with ``do_rigid=False`` (identity rigid) to let non-rigid
    work from the original pre-aligned pose."""
    dir_name = Path(valis_dir).name
    best = None
    best_nrD = float("inf")
    trial_dirs = []

    # Adaptive resolution: cap to actual crop size
    if ref_crop is not None and deco_crop is not None:
        max_dim = _adaptive_valis_resolution(ref_crop, deco_crop, max_dim)

    # Keep non-rigid resolution equal to rigid to avoid OOM/segfault
    # in SimpleElastix (higher res causes subprocess crashes)
    if max_nr_dim is None or max_nr_dim > max_dim:
        max_nr_dim = max_dim

    for pp_entry in pp_candidates:
        # Parse trial entry: support 3/4/5-tuple formats
        extra_valis_kwargs = {}
        if len(pp_entry) == 5:
            pp_name, pp_cls, pp_kwargs, pp_proc_dict, extra_valis_kwargs = pp_entry
        elif len(pp_entry) == 4:
            pp_name, pp_cls, pp_kwargs, pp_proc_dict = pp_entry
        else:
            pp_name, pp_cls, pp_kwargs = pp_entry
            pp_proc_dict = None

        # Support callable extra_valis_kwargs (lazy evaluation for GPU-heavy
        # models like DeDoDe that shouldn't be loaded until the trial runs)
        if callable(extra_valis_kwargs):
            extra_valis_kwargs = extra_valis_kwargs()

        # Allow per-trial resolution overrides (e.g. DeDoDe needs lower res
        # to fit in GPU memory). Pop these before passing to constructor
        # to avoid duplicate keyword arguments.
        trial_max_dim = extra_valis_kwargs.pop("max_image_dim_px", max_dim)
        trial_max_nr_dim = extra_valis_kwargs.pop(
            "max_non_rigid_registration_dim_px", max_nr_dim)
        trial_proc_dim = extra_valis_kwargs.pop(
            "max_processed_image_dim_px", trial_max_dim)
        trial_create_masks = extra_valis_kwargs.pop("create_masks", False)

        results_dir = parent_dir / f"_trial_{pp_name}"
        trial_dirs.append((pp_name, results_dir))

        if results_dir.exists():
            shutil.rmtree(results_dir)

        # Aggressive GPU cleanup before each trial to prevent OOM
        _cleanup_gpu_memory()

        logger.info(f"    Trial {pp_name}: starting"
                    f" (res={trial_max_dim})"
                    f"{' (extras: ' + ', '.join(extra_valis_kwargs.keys()) + ')' if extra_valis_kwargs else ''}")

        reg = registration.Valis(
            str(valis_dir), str(results_dir),
            max_image_dim_px=trial_max_dim,
            max_processed_image_dim_px=trial_proc_dim,
            max_non_rigid_registration_dim_px=trial_max_nr_dim,
            non_rigid_registrar_cls=_make_warper(warper_type,
                                                  cross_modal=cross_modal),
            create_masks=trial_create_masks,
            imgs_ordered=True,
            reference_img_f="01_ref.png",
            align_to_reference=True,
            **extra_valis_kwargs,
        )

        try:
            reg_kwargs = {}
            if pp_proc_dict is not None:
                # Per-image preprocessing (cross-modal optimal)
                reg_kwargs["processor_dict"] = pp_proc_dict
            else:
                # Same preprocessor for both images
                reg_kwargs["brightfield_processing_cls"] = pp_cls
                reg_kwargs["brightfield_processing_kwargs"] = pp_kwargs or {}
            reg.register(**reg_kwargs)
        except Exception as e:
            logger.warning(f"    Trial {pp_name}: VALIS failed ({e})")
            _cleanup_gpu_memory()
            continue

        csv_path = (results_dir / dir_name / "data"
                    / f"{dir_name}_summary.csv")
        m = _read_valis_metrics(csv_path)
        oD = m.get("original_D") or 0
        rD = m.get("rigid_D") or 0
        nrD = m.get("non_rigid_D") or float("inf")

        # Use the BETTER of rigid and non-rigid as the trial score
        effective_D = min(rD, nrD) if rD > 0 else nrD
        logger.info(f"    Trial {pp_name}: orig={oD:.1f} "
                    f"rigid={rD:.1f} nrD={nrD:.1f} effective={effective_D:.1f}")

        # Save preprocessed images for debugging
        try:
            slide_list = list(reg.slide_dict.values())
            for sl in slide_list:
                if sl.processed_img is not None:
                    pimg = sl.processed_img
                    if pimg.ndim == 2:
                        pimg = cv2.cvtColor(pimg, cv2.COLOR_GRAY2BGR)
                    fname = f"trial_{pp_name}_{Path(sl.src_f).stem}_processed.png"
                    cv2.imwrite(str(results_dir / fname), pimg)
        except Exception:
            pass

        # Rigid quality gate: if rigid made things worse, retry with
        # do_rigid=False so non-rigid starts from identity (pre-aligned pose)
        rigid_destroyed = (rD > 0 and oD > 0 and rD > oD * 1.1)
        if rigid_destroyed:
            logger.warning(f"    Trial {pp_name}: rigid DESTROYED alignment "
                           f"(rigid_D={rD:.1f} > original_D={oD:.1f}), "
                           f"retrying with do_rigid=False")
            _cleanup_gpu_memory()
            if results_dir.exists():
                shutil.rmtree(results_dir)

            reg = registration.Valis(
                str(valis_dir), str(results_dir),
                max_image_dim_px=trial_max_dim,
                max_processed_image_dim_px=trial_proc_dim,
                max_non_rigid_registration_dim_px=trial_max_nr_dim,
                non_rigid_registrar_cls=_make_warper(warper_type,
                                                      cross_modal=cross_modal),
                create_masks=True, imgs_ordered=True,
                reference_img_f="01_ref.png",
                align_to_reference=True,
                do_rigid=False,
                **extra_valis_kwargs,
            )
            try:
                retry_kwargs = {}
                if pp_proc_dict is not None:
                    retry_kwargs["processor_dict"] = pp_proc_dict
                else:
                    retry_kwargs["brightfield_processing_cls"] = pp_cls
                    retry_kwargs["brightfield_processing_kwargs"] = pp_kwargs or {}
                reg.register(**retry_kwargs)
            except Exception as re_err:
                logger.warning(f"    Trial {pp_name} do_rigid=False failed: {re_err}")
                _cleanup_gpu_memory()
                continue

            csv_path = (results_dir / dir_name / "data"
                        / f"{dir_name}_summary.csv")
            m = _read_valis_metrics(csv_path)
            nrD = m.get("non_rigid_D") or float("inf")
            effective_D = nrD
            logger.info(f"    Trial {pp_name} (do_rigid=False): nrD={nrD:.1f}")

        if effective_D < best_nrD:
            # Free the previous best registrar before replacing
            if best is not None:
                old_reg = best[0]
                _cleanup_valis_registrar(old_reg)
                del old_reg
            best_nrD = effective_D
            best = (reg, m, results_dir, pp_name)
        else:
            # This trial lost — free its registrar immediately
            _cleanup_valis_registrar(reg)
            del reg

        _cleanup_gpu_memory()
        gc.collect()

        # Early exit: if nrD is good enough, skip remaining trials
        if best_nrD < early_exit_threshold:
            logger.info(f"    Early exit: {best[3]} achieved nrD={best_nrD:.1f} "
                        f"< threshold {early_exit_threshold}")
            break

    if best:
        winning_name = best[3]
        # Keep ALL trial directories for debugging — do NOT delete losers
        logger.info(f"    Selected strategy: {winning_name} "
                    f"(non_rigid_D={best_nrD:.1f})")
        for name, rdir in trial_dirs:
            if rdir.exists():
                tag = "WINNER" if name == winning_name else "kept"
                logger.info(f"      Trial {name}: {tag} — {rdir}")
    return best


def _vips_to_numpy(vips_img) -> np.ndarray:
    import pyvips
    mem = vips_img.write_to_memory()
    arr = np.ndarray(buffer=mem, dtype=np.uint8,
                     shape=[vips_img.height, vips_img.width, vips_img.bands])
    return arr[:, :, :3] if arr.shape[2] == 4 else arr


def _correct_scale_M(M_3x3, deco_proc_rc, ref_proc_rc,
                     deco_full_hw, ref_full_hw):
    dh, dw = deco_full_hw
    rh, rw = ref_full_hw
    S_deco = np.diag([deco_proc_rc[1] / dw, deco_proc_rc[0] / dh, 1.0])
    S_ref_inv = np.diag([rw / ref_proc_rc[1], rh / ref_proc_rc[0], 1.0])
    return S_ref_inv @ M_3x3 @ S_deco


# ═══════════════════════════════════════════════════════════════════════════
# Homography computation (empirical H from VALIS native warping)
# ═══════════════════════════════════════════════════════════════════════════

def _compute_ref_to_deco_H(ref_slide, deco_slide, ref_crop_info, deco_crop_info,
                           use_non_rigid=True, pre_align_dx=0.0, pre_align_dy=0.0):
    """Compute a 3×3 homography mapping REF full-res → DECO full-res.

    ``pre_align_dx/dy`` are the crop-pixel shifts that were applied to the
    DECO image before VALIS registration.  VALIS outputs coordinates in
    the *shifted*-DECO space, so we undo the shift here when converting
    back to the original DECO full-resolution coordinate frame.
    """
    ref_ox, ref_oy = ref_crop_info["full_origin"]
    ref_ds = ref_crop_info["downsample"]
    ref_cw, ref_ch = ref_crop_info["crop_size"]
    deco_ox, deco_oy = deco_crop_info["full_origin"]
    deco_ds = deco_crop_info["downsample"]
    deco_cw, deco_ch = deco_crop_info["crop_size"]

    try:
        # VALIS warp_xy_from_to expects coordinates in the ORIGINAL
        # input image space (crop pixel coords), NOT processed space.
        # VALIS internally scales from input→processed→registered and
        # back, using slide_dimensions_wh / processed_img_shape_rc.
        ref_proc_h, ref_proc_w = ref_slide.processed_img_shape_rc
        deco_proc_h, deco_proc_w = deco_slide.processed_img_shape_rc

        logger.info(f"    H compute: REF crop={ref_cw}x{ref_ch} proc={ref_proc_w}x{ref_proc_h} "
                    f"ds={ref_ds:.2f} origin=({ref_ox},{ref_oy})")
        logger.info(f"    H compute: DECO crop={deco_cw}x{deco_ch} proc={deco_proc_w}x{deco_proc_h} "
                    f"ds={deco_ds:.2f} origin=({deco_ox},{deco_oy})")

        n_grid = 16  # denser grid = better affine fit from non-rigid warp
        # Build grid in CROP pixel coords (what VALIS expects)
        xs = np.linspace(ref_cw * 0.05, ref_cw * 0.95, n_grid)
        ys = np.linspace(ref_ch * 0.05, ref_ch * 0.95, n_grid)
        gx, gy = np.meshgrid(xs, ys)
        src_crop = np.column_stack([gx.ravel(), gy.ravel()])
        # VALIS returns dst in DECO crop pixel coords
        dst_crop = ref_slide.warp_xy_from_to(src_crop, deco_slide,
                                              non_rigid=use_non_rigid)

        # Convert crop coords → full-res coords
        src_full = np.column_stack([
            src_crop[:, 0] * ref_ds + ref_ox,
            src_crop[:, 1] * ref_ds + ref_oy,
        ]).astype(np.float64)
        dst_full = np.column_stack([
            (dst_crop[:, 0] + pre_align_dx) * deco_ds + deco_ox,
            (dst_crop[:, 1] + pre_align_dy) * deco_ds + deco_oy,
        ]).astype(np.float64)

        valid = np.isfinite(dst_full).all(axis=1)
        src_full, dst_full = src_full[valid], dst_full[valid]
        logger.info(f"    H compute: {len(src_full)}/{n_grid*n_grid} valid warp points")

        # Log sample point mapping for debugging
        if len(src_full) >= 4:
            for i in [0, len(src_full)//3, 2*len(src_full)//3, -1]:
                logger.debug(f"    H sample: REF({src_full[i,0]:.0f},{src_full[i,1]:.0f}) "
                            f"→ DECO({dst_full[i,0]:.0f},{dst_full[i,1]:.0f})")

        if len(src_full) >= 3:
            M_2x3, inliers = cv2.estimateAffine2D(
                src_full, dst_full, method=cv2.RANSAC,
                ransacReprojThreshold=25.0, maxIters=10000,
                confidence=0.999)
            if M_2x3 is not None:
                H = np.vstack([M_2x3, [0, 0, 1]])
                sx_v = np.sqrt(H[0, 0] ** 2 + H[1, 0] ** 2)
                exp_scale = (deco_cw * deco_ds) / (ref_cw * ref_ds)
                ratio = sx_v / exp_scale if exp_scale > 0 else 0
                if 0.7 < ratio < 1.3:
                    n_in = int(inliers.sum()) if inliers is not None else len(src_full)
                    logger.info(f"    H from VALIS native warp: "
                                f"{n_in}/{len(src_full)} inliers, "
                                f"scale={sx_v:.4f} (expected={exp_scale:.4f}, "
                                f"ratio={ratio:.3f})")
                    return H
                else:
                    logger.warning(f"    H native warp scale check FAILED: "
                                  f"scale={sx_v:.4f} expected={exp_scale:.4f} "
                                  f"ratio={ratio:.3f} (need 0.7-1.3)")
        logger.warning("    Native warp H fitting failed, falling back to rigid")
    except Exception as e:
        logger.warning(f"    VALIS native warp failed ({e}), rigid fallback")

    ref_proc_h, ref_proc_w = ref_slide.processed_img_shape_rc
    deco_proc_h, deco_proc_w = deco_slide.processed_img_shape_rc
    T_ref = np.array([[1 / ref_ds, 0, -ref_ox / ref_ds],
                      [0, 1 / ref_ds, -ref_oy / ref_ds], [0, 0, 1]])
    S1 = np.diag([ref_proc_w / ref_cw, ref_proc_h / ref_ch, 1.0])
    M_ref_inv = np.linalg.inv(ref_slide.M)
    S2 = np.diag([deco_cw / deco_proc_w, deco_ch / deco_proc_h, 1.0])
    # Undo pre-alignment shift: insert T_unshift between crop-space
    # and full-res conversion so the rigid composition maps to the
    # *original* DECO coordinate frame, not the shifted one.
    T_unshift = np.array([[1, 0, pre_align_dx],
                          [0, 1, pre_align_dy], [0, 0, 1]])
    T_deco = np.array([[deco_ds, 0, deco_ox],
                       [0, deco_ds, deco_oy], [0, 0, 1]])
    H = T_deco @ T_unshift @ S2 @ deco_slide.M @ M_ref_inv @ S1 @ T_ref
    logger.info("    H from rigid composition (no non-rigid correction)")
    return H


# ═══════════════════════════════════════════════════════════════════════════
# Intermediate result save/load (crash recovery for local re-registration)
# ═══════════════════════════════════════════════════════════════════════════

def _save_intermediate_valis_result(tissue_dir, pass2_warps, H_ref_to_deco,
                                     h_verif_err, h_verif_max, metrics,
                                     use_method, warp_method, overlay_path,
                                     chosen_pp):
    """Save baseline result pickle so subprocess crashes don't lose data.

    Called after full-tissue ROI warp but BEFORE local re-registration
    (which uses SimpleElastix and can segfault).  If the subprocess
    crashes, ``_run_valis_on_pair_safe`` reads this file instead.
    """
    import pickle
    warped_rois = []
    for w in pass2_warps:
        warped_rois.append({
            "roi_idx": w["roi_idx"],
            "deco_coords_fullres": w["deco_pts_fullres"].tolist(),
            "warp_method": w.get("warp_source", "unknown"),
        })
    effective_method = f"valis_{use_method}"
    result = {
        "success": True, "method": effective_method,
        "warp_method": warp_method, "overlay_path": overlay_path,
        "metrics": metrics,
        "H_ref_to_deco": (H_ref_to_deco.tolist()
                          if H_ref_to_deco is not None else None),
        "h_verification_error_px": (float(h_verif_err)
                                    if h_verif_err is not None else None),
        "h_verification_max_px": (float(h_verif_max)
                                  if h_verif_max is not None else None),
        "warped_rois": warped_rois,
        "roi_warp_source": "valis",
        "_is_intermediate": True,
    }
    if chosen_pp:
        result["chosen_preprocessor"] = chosen_pp
    base_pkl = Path(tissue_dir) / "_valis_result_base.pkl"
    try:
        with open(base_pkl, "wb") as f:
            pickle.dump(result, f)
    except Exception as e:
        logger.warning(f"    Failed to save intermediate result: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# Subprocess isolation for SimpleElastix (catches native segfaults)
# ═══════════════════════════════════════════════════════════════════════════

def _valis_pair_worker_fn(tissue_dir_str, pair_idx,
                           result_file_str, kwargs_dict):
    """Target for multiprocessing.Process — reads crops from disk,
    runs _run_valis_on_pair, and writes the result dict to a pickle file.

    Crops are read from ``tissue_dir/ref_crop.png`` and ``tissue_dir/deco_crop.png``
    (already written by ``_align_one_pair``).  This avoids pickling large
    numpy arrays across the process boundary, saving ~2× crop memory.
    """
    import pickle
    tissue_dir = Path(tissue_dir_str)
    try:
        ref_bgr = cv2.imread(str(tissue_dir / "ref_crop.png"))
        deco_bgr = cv2.imread(str(tissue_dir / "deco_crop.png"))
        if ref_bgr is None or deco_bgr is None:
            raise RuntimeError("Could not read crop PNGs from disk")
        ref_crop = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
        deco_crop = cv2.cvtColor(deco_bgr, cv2.COLOR_BGR2RGB)
        del ref_bgr, deco_bgr

        result = _run_valis_on_pair(
            ref_crop, deco_crop, tissue_dir, pair_idx,
            **kwargs_dict)
    except Exception as e:
        result = {"success": False, "error": str(e)}
    with open(result_file_str, "wb") as f:
        pickle.dump(result, f)


def _run_valis_on_pair_safe(ref_crop, deco_crop, tissue_dir, pair_idx,
                             **kwargs):
    """Run VALIS registration in a subprocess to isolate memory.

    All VALIS work (registration, H computation, overlay, ROI warping)
    happens in the subprocess.  When it exits, ALL memory is freed by the OS.
    If the subprocess crashes (OOM / segfault), we return a failure result
    rather than retrying in-process — the in-process fallback would face the
    same OOM and leak memory into the main process.

    Crops are passed via disk (ref_crop.png / deco_crop.png already written
    by ``_align_one_pair``) to avoid duplicating large arrays in pickle.
    """
    import multiprocessing as mp
    import pickle

    tissue_dir = Path(tissue_dir)
    tissue_dir.mkdir(exist_ok=True)
    result_file = tissue_dir / "_valis_result.pkl"
    result_file.unlink(missing_ok=True)

    # Filter out ref_crop / deco_crop from kwargs — subprocess reads from disk
    valis_kwargs = {k: v for k, v in kwargs.items()
                    if k not in ("ref_crop", "deco_crop")}

    _log_memory(f"tissue {pair_idx} subprocess launch")
    logger.info(f"  Tissue {pair_idx}: running VALIS in subprocess...")
    ctx = mp.get_context("spawn")
    p = ctx.Process(
        target=_valis_pair_worker_fn,
        args=(str(tissue_dir), pair_idx,
              str(result_file), valis_kwargs),
    )
    p.start()
    # Free the crops in the MAIN process now — subprocess reads from disk
    del ref_crop, deco_crop
    _cleanup_gpu_memory()

    p.join(timeout=1200)

    if p.is_alive():
        logger.warning("  VALIS subprocess timed out, killing...")
        p.kill()
        p.join()

    base_pkl = tissue_dir / "_valis_result_base.pkl"

    if p.exitcode == 0 and result_file.exists():
        with open(result_file, "rb") as f:
            result = pickle.load(f)
        result_file.unlink(missing_ok=True)

        # If the subprocess completed but the final result failed
        # (e.g. local re-registration threw a Python exception caught by
        # the outer try/except), prefer the intermediate baseline result
        # which has the successful registration + warped ROIs.
        if not result.get("success") and base_pkl.exists():
            try:
                with open(base_pkl, "rb") as f:
                    base_result = pickle.load(f)
                base_pkl.unlink(missing_ok=True)
                logger.info(
                    f"  Tissue {pair_idx}: subprocess returned failure but "
                    f"baseline has {len(base_result.get('warped_rois', []))} "
                    f"warped ROIs — using baseline")
                _log_memory(f"tissue {pair_idx} subprocess done (baseline)")
                return base_result
            except Exception:
                pass

        base_pkl.unlink(missing_ok=True)
        _log_memory(f"tissue {pair_idx} subprocess done")
        return result

    exit_hex = f"0x{p.exitcode & 0xFFFFFFFF:08X}" if p.exitcode else "?"
    logger.warning(
        f"  VALIS subprocess crashed (exit={exit_hex}).")
    result_file.unlink(missing_ok=True)

    # ── Crash recovery: check for intermediate result pickle ──
    # _run_valis_on_pair saves a baseline result (with full-tissue warped
    # ROIs) BEFORE attempting local re-registration.  If the subprocess
    # segfaulted during local re-reg, the baseline is still on disk.
    if base_pkl.exists():
        try:
            with open(base_pkl, "rb") as f:
                result = pickle.load(f)
            base_pkl.unlink(missing_ok=True)
            logger.info(
                f"  Tissue {pair_idx}: recovered baseline result "
                f"({len(result.get('warped_rois', []))} ROIs warped)")
            return result
        except Exception as rec_err:
            logger.warning(f"  Failed to recover baseline: {rec_err}")

    return {"success": False,
            "error": f"Subprocess crashed (exit={exit_hex})"}


# ═══════════════════════════════════════════════════════════════════════════
# Local alignment quality assessment
# ═══════════════════════════════════════════════════════════════════════════

def _smoothed_gradient(img):
    """Standalone SmoothedGradient — converts any image to a structural
    density map suitable for cross-modal NCC comparison.

    Mirrors SmoothedGradientProcessor.process_image() (lines 201-211).
    Accepts BGR, RGB, or grayscale uint8 array.  Returns uint8.
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    sx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(sx ** 2 + sy ** 2)
    mag = np.clip(mag / (mag.max() + 1e-6) * 255, 0, 255).astype(np.uint8)
    smoothed = cv2.GaussianBlur(mag, (15, 15), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(smoothed)


def _ncc(a, b):
    """Normalized cross-correlation between two uint8 arrays (same shape)."""
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    denom = max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
    return float(np.dot(a, b) / denom)


def _assess_local_alignment(ref_slide, deco_slide, ref_crop, deco_crop,
                            use_nr=True, grid_n=8, tile_sub=4):
    """Measure per-tile alignment quality after full-tissue VALIS.

    Returns
    -------
    bad_grid : np.ndarray, shape (grid_n, grid_n), dtype bool
        True for tiles flagged as poorly aligned.
    tile_metrics : list[dict]
        Per-tile metrics for logging (row, col, ncc, residual_rms, tissue_frac).
    """
    ref_h, ref_w = ref_crop.shape[:2]
    deco_h, deco_w = deco_crop.shape[:2]

    # Tile boundaries in ref crop pixel space
    tile_w = ref_w / grid_n
    tile_h = ref_h / grid_n

    # ── Build dense grid of sample points ──
    # For each tile, create a tile_sub × tile_sub sub-grid inside the tile.
    all_pts = []  # (N, 2) in ref crop coords
    tile_idx = []  # which tile each point belongs to
    for r in range(grid_n):
        for c in range(grid_n):
            x0 = c * tile_w
            y0 = r * tile_h
            x1 = (c + 1) * tile_w
            y1 = (r + 1) * tile_h
            xs = np.linspace(x0 + tile_w * 0.1, x1 - tile_w * 0.1, tile_sub)
            ys = np.linspace(y0 + tile_h * 0.1, y1 - tile_h * 0.1, tile_sub)
            for y in ys:
                for x in xs:
                    all_pts.append([x, y])
                    tile_idx.append(r * grid_n + c)

    all_pts = np.array(all_pts, dtype=np.float64)
    tile_idx = np.array(tile_idx, dtype=np.int32)

    # Batch warp all points through non-rigid
    try:
        warped_pts = ref_slide.warp_xy_from_to(all_pts, deco_slide,
                                               non_rigid=use_nr)
    except Exception:
        # If warp fails, can't assess → assume all OK
        return (np.zeros((grid_n, grid_n), dtype=bool), [])

    # ── Per-tile analysis ──
    bad_grid = np.zeros((grid_n, grid_n), dtype=bool)
    tile_metrics = []

    RESIDUAL_RMS_THRESH = 5.0
    NCC_THRESH = 0.3
    TISSUE_FRAC_MIN = 0.15

    ref_gray = cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY) if ref_crop.ndim == 3 else ref_crop

    for r in range(grid_n):
        for c in range(grid_n):
            idx = r * grid_n + c
            mask = tile_idx == idx
            src = all_pts[mask]     # ref crop coords
            dst = warped_pts[mask]  # deco crop coords

            x0 = int(c * tile_w)
            y0 = int(r * tile_h)
            x1 = min(int((c + 1) * tile_w), ref_w)
            y1 = min(int((r + 1) * tile_h), ref_h)

            # Tissue fraction in ref tile
            tile_gray = ref_gray[y0:y1, x0:x1]
            tissue_frac = float(np.mean(tile_gray < 220))

            # --- Displacement consistency (local affine residual) ---
            residual_rms = 0.0
            if len(src) >= 6:
                M_local, _ = cv2.estimateAffine2D(
                    src.astype(np.float32), dst.astype(np.float32),
                    method=cv2.LMEDS)
                if M_local is not None:
                    ones = np.ones((len(src), 1), dtype=np.float64)
                    predicted = (M_local @ np.hstack([src, ones]).T).T
                    residuals = np.linalg.norm(dst - predicted, axis=1)
                    residual_rms = float(np.sqrt(np.mean(residuals ** 2)))

            # --- SmoothedGradient NCC (only if enough tissue) ---
            ncc_val = 1.0  # default: assume good
            if tissue_frac >= TISSUE_FRAC_MIN:
                # Ref tile
                ref_tile = ref_crop[y0:y1, x0:x1]
                # Deco tile: use median of warped destination points as center
                if len(dst) > 0:
                    dx_med = np.median(dst[:, 0])
                    dy_med = np.median(dst[:, 1])
                    dw = x1 - x0
                    dh = y1 - y0
                    dx0 = max(0, int(dx_med - dw / 2))
                    dy0 = max(0, int(dy_med - dh / 2))
                    dx1 = min(deco_w, dx0 + dw)
                    dy1 = min(deco_h, dy0 + dh)
                    # Ensure same size
                    actual_w = dx1 - dx0
                    actual_h = dy1 - dy0
                    if actual_w > 20 and actual_h > 20:
                        deco_tile = deco_crop[dy0:dy1, dx0:dx1]
                        # Resize to match if needed
                        ref_t_resized = cv2.resize(ref_tile, (actual_w, actual_h))
                        sg_ref = _smoothed_gradient(ref_t_resized)
                        sg_deco = _smoothed_gradient(deco_tile)
                        ncc_val = _ncc(sg_ref, sg_deco)

            # Flag decision
            is_bad = False
            if residual_rms > RESIDUAL_RMS_THRESH:
                is_bad = True
            if tissue_frac >= TISSUE_FRAC_MIN and ncc_val < NCC_THRESH:
                is_bad = True

            bad_grid[r, c] = is_bad
            tile_metrics.append({
                "row": r, "col": c,
                "tissue_frac": round(tissue_frac, 3),
                "residual_rms": round(residual_rms, 2),
                "ncc": round(ncc_val, 3),
                "bad": is_bad,
            })

    return bad_grid, tile_metrics


def _find_misaligned_regions(bad_grid, crop_w, crop_h,
                             min_dim=400, max_frac=0.75,
                             overlap_frac=0.15, max_regions=4):
    """Convert a bad-tile grid into crop region specs for local re-registration.

    Returns list of dicts with name, x0, y0, x1, y1 (crop pixel coords),
    compatible with _make_quadrant_crop_info().
    """
    from scipy import ndimage

    grid_n = bad_grid.shape[0]
    if not bad_grid.any():
        return []

    # Connected component labeling
    labeled, n_components = ndimage.label(bad_grid)
    if n_components == 0:
        return []

    tile_w = crop_w / grid_n
    tile_h = crop_h / grid_n
    crop_area = crop_w * crop_h

    regions = []
    for comp_id in range(1, n_components + 1):
        comp_mask = labeled == comp_id
        rows, cols = np.where(comp_mask)
        if len(rows) == 0:
            continue

        # Bounding box in tile coords → pixel coords with overlap padding
        r_min, r_max = rows.min(), rows.max()
        c_min, c_max = cols.min(), cols.max()

        pad_w = int(round(crop_w * overlap_frac / 2))
        pad_h = int(round(crop_h * overlap_frac / 2))

        x0 = max(0, int(c_min * tile_w) - pad_w)
        y0 = max(0, int(r_min * tile_h) - pad_h)
        x1 = min(crop_w, int((c_max + 1) * tile_w) + pad_w)
        y1 = min(crop_h, int((r_max + 1) * tile_h) + pad_h)

        rw = x1 - x0
        rh = y1 - y0

        # Filters
        if rw < min_dim or rh < min_dim:
            continue
        if (rw * rh) > max_frac * crop_area:
            continue

        regions.append({
            "name": f"R{len(regions)}",
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "n_bad_tiles": int(comp_mask.sum()),
        })

    # Sort by area descending, cap
    regions.sort(key=lambda r: (r["x1"] - r["x0"]) * (r["y1"] - r["y0"]),
                 reverse=True)
    return regions[:max_regions]


def _save_quality_debug(ref_crop, bad_grid, tile_metrics, regions, debug_dir):
    """Save quality assessment debug images."""
    try:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)

        ref_h, ref_w = ref_crop.shape[:2]
        grid_n = bad_grid.shape[0]
        tile_w = ref_w / grid_n
        tile_h = ref_h / grid_n

        # Quality grid overlay on ref crop
        overlay = ref_crop.copy()
        for m in tile_metrics:
            r, c = m["row"], m["col"]
            x0 = int(c * tile_w)
            y0 = int(r * tile_h)
            x1 = int((c + 1) * tile_w)
            y1 = int((r + 1) * tile_h)
            if m["bad"]:
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 255), 2)
            else:
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 200, 0), 1)
            # NCC label
            ncc_str = f"{m['ncc']:.2f}"
            cv2.putText(overlay, ncc_str,
                        (x0 + 2, y0 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)

        # Draw misaligned regions
        for reg in regions:
            cv2.rectangle(overlay,
                          (reg["x0"], reg["y0"]),
                          (reg["x1"], reg["y1"]),
                          (0, 0, 255), 3)
            cv2.putText(overlay, reg["name"],
                        (reg["x0"] + 5, reg["y0"] + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imwrite(str(debug_dir / "quality_grid.png"), overlay)
    except Exception as e:
        logger.warning(f"    Failed to save quality debug: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# Quadrant helpers for per-tissue VALIS
# ═══════════════════════════════════════════════════════════════════════════

def _compute_quadrant_specs(crop_w, crop_h, overlap_frac=0.15):
    """Compute adaptive split regions for a crop.

    For roughly square tissues (aspect ≤ 1.8): returns 4 overlapping quadrants.
    For elongated tissues (aspect > 1.8): returns 2 halves along the long axis.
    This avoids creating regions with mostly background for narrow tissues.

    Returns list of dicts with name, x0, y0, x1, y1 (crop pixel coords).
    """
    aspect = max(crop_w, crop_h) / max(min(crop_w, crop_h), 1)
    ov_w = int(round(crop_w * overlap_frac / 2))
    ov_h = int(round(crop_h * overlap_frac / 2))

    if aspect > 1.8 and crop_w >= crop_h:
        # Wide tissue → split into LEFT / RIGHT halves (full height each)
        mid_w = crop_w // 2
        return [
            {"name": "L", "x0": 0,           "y0": 0, "x1": mid_w + ov_w, "y1": crop_h},
            {"name": "R", "x0": mid_w - ov_w, "y0": 0, "x1": crop_w,       "y1": crop_h},
        ]
    elif aspect > 1.8 and crop_h > crop_w:
        # Tall tissue → split into TOP / BOTTOM halves (full width each)
        mid_h = crop_h // 2
        return [
            {"name": "T", "x0": 0, "y0": 0,           "x1": crop_w, "y1": mid_h + ov_h},
            {"name": "B", "x0": 0, "y0": mid_h - ov_h, "x1": crop_w, "y1": crop_h},
        ]
    else:
        # Square-ish tissue → 4 quadrants
        mid_w = crop_w // 2
        mid_h = crop_h // 2
        return [
            {"name": "TL", "x0": 0,            "y0": 0,            "x1": mid_w + ov_w, "y1": mid_h + ov_h},
            {"name": "TR", "x0": mid_w - ov_w,  "y0": 0,            "x1": crop_w,       "y1": mid_h + ov_h},
            {"name": "BL", "x0": 0,            "y0": mid_h - ov_h,  "x1": mid_w + ov_w, "y1": crop_h},
            {"name": "BR", "x0": mid_w - ov_w,  "y0": mid_h - ov_h,  "x1": crop_w,       "y1": crop_h},
        ]


def _make_quadrant_crop_info(parent_info, qspec):
    """Derive crop_info for a quadrant sub-region from its parent."""
    ds = parent_info["downsample"]
    pox, poy = parent_info["full_origin"]
    qw = qspec["x1"] - qspec["x0"]
    qh = qspec["y1"] - qspec["y0"]
    return {
        "full_origin": (pox + qspec["x0"] * ds, poy + qspec["y0"] * ds),
        "full_size": (qw * ds, qh * ds),
        "crop_size": (qw, qh),
        "downsample": ds,
        "level": parent_info.get("level", 0),
    }


def _run_valis_on_quadrant(quad_ref, quad_deco, quad_dir, quad_name,
                           valis_res, nr_res, warper_type, pp_entry,
                           cross_modal=True, do_rigid=True):
    """Run VALIS registration on a single quadrant crop pair.

    Parameters
    ----------
    do_rigid : bool
        If False, skip rigid registration entirely (pass do_rigid=False
        to VALIS). Use this for pre-aligned sub-regions where rigid
        would risk catastrophic rotation.

    Returns dict with ``success``, ``ref_slide``, ``deco_slide``,
    ``registrar``, ``metrics``, ``best_method``.
    Caller is responsible for cleaning up the registrar.
    """
    quad_dir = Path(quad_dir)
    quad_dir.mkdir(parents=True, exist_ok=True)

    valis_dir = quad_dir / "valis_temp"
    if valis_dir.exists():
        shutil.rmtree(valis_dir)
    valis_dir.mkdir()

    results_dir = quad_dir / "valis_results"
    if results_dir.exists():
        shutil.rmtree(results_dir)

    ref_path = valis_dir / "01_ref.png"
    deco_path = valis_dir / "02_deco.png"
    cv2.imwrite(str(ref_path), cv2.cvtColor(quad_ref, cv2.COLOR_RGB2BGR))

    # Low-contrast DECO enhancement
    gray_check = cv2.cvtColor(quad_deco, cv2.COLOR_RGB2GRAY)
    deco_for_valis = quad_deco
    if float(gray_check.std()) < 30:
        clahe_pre = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        enhanced = quad_deco.copy()
        for c in range(3):
            enhanced[:, :, c] = clahe_pre.apply(quad_deco[:, :, c])
        deco_for_valis = enhanced
    cv2.imwrite(str(deco_path), cv2.cvtColor(deco_for_valis, cv2.COLOR_RGB2BGR))

    # Unpack preprocessor entry (3/4/5-tuple)
    extra_valis_kw = {}
    if len(pp_entry) == 5:
        pp_name, bf_cls, bf_kwargs, bf_proc_dict, extra_valis_kw = pp_entry
    elif len(pp_entry) == 4:
        pp_name, bf_cls, bf_kwargs, bf_proc_dict = pp_entry
    else:
        pp_name, bf_cls, bf_kwargs = pp_entry
        bf_proc_dict = None

    valis_init_kwargs = dict(
        max_image_dim_px=valis_res,
        max_processed_image_dim_px=valis_res,
        max_non_rigid_registration_dim_px=nr_res,
        non_rigid_registrar_cls=_make_warper(warper_type,
                                              cross_modal=cross_modal),
        create_masks=True, imgs_ordered=True,
        reference_img_f="01_ref.png",
        align_to_reference=True,
        **extra_valis_kw,
    )
    if not do_rigid:
        valis_init_kwargs["do_rigid"] = False

    try:
        reg = registration.Valis(str(valis_dir), str(results_dir),
                                 **valis_init_kwargs)
        reg_kwargs = {}
        if bf_proc_dict is not None:
            reg_kwargs["processor_dict"] = bf_proc_dict
        else:
            reg_kwargs["brightfield_processing_cls"] = bf_cls
            reg_kwargs["brightfield_processing_kwargs"] = bf_kwargs or {}
        reg.register(**reg_kwargs)
    except Exception as e:
        logger.warning(f"    Quad {quad_name}: VALIS failed ({e})")
        return {"success": False, "error": str(e)}

    summary_csv = results_dir / "valis_temp" / "data" / "valis_temp_summary.csv"
    metrics = _read_valis_metrics(summary_csv)
    orig_D = metrics.get("original_D") or 0
    rigid_D = metrics.get("rigid_D") or 0
    nr_D = metrics.get("non_rigid_D") or 0
    best = metrics.get("best_method", "rigid")

    # If rigid destroyed alignment, retry with do_rigid=False
    # (skip this block if we already started without rigid)
    if do_rigid and rigid_D > 0 and orig_D > 0 and rigid_D > orig_D * 1.1:
        logger.info(f"    Quad {quad_name}: rigid destroyed, retrying do_rigid=False")
        _cleanup_gpu_memory()
        if results_dir.exists():
            shutil.rmtree(results_dir)
        try:
            reg = registration.Valis(
                str(valis_dir), str(results_dir),
                max_image_dim_px=valis_res,
                max_processed_image_dim_px=valis_res,
                max_non_rigid_registration_dim_px=nr_res,
                non_rigid_registrar_cls=_make_warper(warper_type,
                                                      cross_modal=cross_modal),
                create_masks=True, imgs_ordered=True,
                reference_img_f="01_ref.png",
                align_to_reference=True,
                do_rigid=False,
            )
            retry_kwargs = dict(reg_kwargs)
            reg.register(**retry_kwargs)
            metrics2 = _read_valis_metrics(
                results_dir / "valis_temp" / "data" / "valis_temp_summary.csv")
            if (metrics2.get("non_rigid_D") or float("inf")) < rigid_D:
                metrics = metrics2
                best = metrics.get("best_method", "non_rigid")
        except Exception:
            pass

    slides = list(reg.slide_dict.values())
    if len(slides) < 2:
        return {"success": False, "error": "< 2 slides"}

    # Save overlap images for debugging
    overlap_dir = results_dir / "valis_temp" / "overlaps"
    if overlap_dir.exists():
        for ov_file in overlap_dir.glob("*.png"):
            try:
                shutil.copy2(str(ov_file), str(quad_dir / ov_file.name))
            except Exception:
                pass

    logger.info(f"    Quad {quad_name}: origD={orig_D:.1f} rigidD={rigid_D:.1f} "
                f"nrD={nr_D:.1f} best={best}")

    # Quality gate: reject garbage quadrants
    final_D = nr_D if best == "non_rigid" else rigid_D
    if final_D > 30:
        logger.warning(f"    Quad {quad_name}: REJECTED — finalD={final_D:.1f} > 30")
        _cleanup_valis_registrar(reg)
        return {"success": False, "error": f"poor quality D={final_D:.1f}"}
    if orig_D > 10 and final_D > orig_D * 0.9:
        logger.warning(f"    Quad {quad_name}: REJECTED — finalD={final_D:.1f} "
                       f">= 90% of origD={orig_D:.1f}")
        _cleanup_valis_registrar(reg)
        return {"success": False, "error": f"alignment did not improve"}

    return {
        "success": True,
        "ref_slide": slides[0],
        "deco_slide": slides[1],
        "registrar": reg,
        "metrics": metrics,
        "best_method": best,
        "use_nr": best == "non_rigid",
    }


# ═══════════════════════════════════════════════════════════════════════════
# Core VALIS alignment on a single tissue pair
# ═══════════════════════════════════════════════════════════════════════════

def _run_valis_on_pair(ref_crop, deco_crop, tissue_dir, pair_idx, **kwargs):
    tissue_dir = Path(tissue_dir)
    tissue_dir.mkdir(exist_ok=True)
    debug_dir = tissue_dir / "debug"
    debug_dir.mkdir(exist_ok=True)

    try:
        valis_dir = tissue_dir / "valis_temp"
        if valis_dir.exists():
            shutil.rmtree(valis_dir)
        valis_dir.mkdir()
        ref_path = valis_dir / "01_ref.png"
        deco_path = valis_dir / "02_deco.png"
        cv2.imwrite(str(ref_path), cv2.cvtColor(ref_crop, cv2.COLOR_RGB2BGR))

        # ── DECO crop for VALIS (no pre-alignment) ─────────────────
        # The DECO bbox is projected from REF using the non-rigid global
        # warp, so the crop is already well-centred on the tissue.
        # Pre-alignment via rigid anchor_H was removed because it
        # disagrees with the non-rigid projection and pushes tissue
        # out of frame.
        deco_for_valis = deco_crop
        pre_align_dx = 0.0
        pre_align_dy = 0.0

        gray_check = cv2.cvtColor(deco_for_valis, cv2.COLOR_RGB2GRAY)
        deco_contrast_std = float(gray_check.std())
        if deco_contrast_std < 30:
            clahe_pre = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
            deco_enhanced = deco_for_valis.copy()
            for c in range(3):
                deco_enhanced[:, :, c] = clahe_pre.apply(deco_for_valis[:, :, c])
            logger.info(
                f"    Low-contrast DECO (std={deco_contrast_std:.1f}): "
                f"applied per-channel CLAHE for VALIS input")
            deco_for_valis = deco_enhanced
        cv2.imwrite(str(deco_path),
                    cv2.cvtColor(deco_for_valis, cv2.COLOR_RGB2BGR))

        gray_ref = cv2.cvtColor(ref_crop, cv2.COLOR_RGB2GRAY)
        clahe_obj = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cv2.imwrite(str(debug_dir / "ref_preprocessed.png"),
                    255 - clahe_obj.apply(gray_ref))
        gray_deco = cv2.cvtColor(deco_crop, cv2.COLOR_RGB2GRAY)
        cv2.imwrite(str(debug_dir / "deco_preprocessed.png"),
                    255 - clahe_obj.apply(gray_deco))

        # ── Registration (single or multi-preprocessor) ──────────────
        chosen_pp = None
        warper_type = kwargs.pop("_warper_type", "simpleelastix")
        cross_modal = True  # unstained pipeline is always cross-modal
        pp_candidates = kwargs.get("preprocessor_candidates")

        # Default strategy candidates for cross-modal registration.
        #
        # Tried in order; first to achieve nrD < 10 wins (early exit).
        # Format: (name, pp_cls, pp_kwargs, processor_dict, extra_valis_kwargs)
        # extra_valis_kwargs overrides Valis constructor params per-trial.
        if not pp_candidates:
            # Lazy factory for DeDoDe: creates a fresh matcher with DeDoDe
            # as the sole feature detector, avoiding double GPU loading
            # (DiskFD + DeDoDe). Only loads when the trial actually runs.
            def _dedode_kwargs():
                _cleanup_gpu_memory()
                dd = DeDoDeFD(num_features=7500)
                return {
                    "matcher": feature_matcher.LightGlueMatcher(dd),
                    # DeDoDe's DINOv2 ViT-L/14 attention matrix scales O(n²)
                    # with image size. At 2048px it needs ~25GB VRAM; at
                    # 1024px it needs ~6GB (fits 16GB GPU) while still
                    # providing enough resolution for neural features.
                    "max_image_dim_px": 1024,
                    # Masks help focus feature detection on tissue areas
                    "create_masks": True,
                }

            pp_candidates = []

            # 1. DeDoDe — neural feature detector (lazy-loaded)
            #    Requires torch + valis DeDoDeFD. Works on CPU but
            #    impractically slow (ViT-L/14 on 1024px = minutes per crop).
            if DEDODE_AVAILABLE:
                pp_candidates.append(
                    ("DeDoDe", Luminosity, {}, None, _dedode_kwargs)
                )
            else:
                logger.info("    Skipping DeDoDe trial — not available (torch or valis DeDoDeFD missing)")

            # 2. MicroRigid — high-res rigid refinement + SmoothedGrad (CPU OK)
            pp_candidates.append(
                ("MicroRigid", SmoothedGradientProcessor, {"blur_ksize": 3}, None,
                 {"micro_rigid_registrar_cls": MicroRigidRegistrar})
            )
            # 3. CannyDilate — edge-based structural (CPU OK)
            pp_candidates.append(
                ("CannyDilate", CannyDilateProcessor, {}, None, {})
            )
            # 4. SmoothedGrad — density-map fallback (CPU OK)
            pp_candidates.append(
                ("SmoothedGrad", SmoothedGradientProcessor, {"blur_ksize": 3}, None, {})
            )
            # 5. Luminosity — VALIS built-in last resort (CPU OK)
            pp_candidates.append(
                ("Luminosity", Luminosity, {}, None, {})
            )

            # Reorder based on priority string from settings (e.g. "CannyDilate,DeDoDe,...")
            priority_str = kwargs.get("preferred_preprocessor", "").strip()
            if priority_str:
                priority_order = [p.strip() for p in priority_str.split(",") if p.strip()]
                by_name = {c[0]: c for c in pp_candidates}
                reordered = []
                for name in priority_order:
                    if name in by_name:
                        reordered.append(by_name.pop(name))
                # Append any remaining candidates not in the priority list
                for c in pp_candidates:
                    if c[0] in by_name:
                        reordered.append(c)
                        del by_name[c[0]]
                if reordered:
                    pp_candidates = reordered
                    logger.info(f"    Preprocessor order (from settings): "
                                f"{[c[0] for c in pp_candidates]}")

        # Adaptive resolution: cap to actual crop dimensions
        valis_res_requested = kwargs.get("valis_processing_resolution", 2048)
        valis_res = _adaptive_valis_resolution(
            ref_crop, deco_for_valis, valis_res_requested)
        logger.info(f"    VALIS resolution: {valis_res} "
                    f"(requested={valis_res_requested})")

        # Non-rigid resolution: 2× rigid, capped to actual crop size
        nr_res = min(valis_res * 2, 4096)
        actual_max = max(max(ref_crop.shape[:2]),
                         max(deco_for_valis.shape[:2]))
        nr_res = min(nr_res, actual_max)
        logger.info(f"    Non-rigid resolution: {nr_res} (rigid={valis_res})")

        if len(pp_candidates) > 1:
            trial = _run_registration_trials(
                valis_dir, tissue_dir, pp_candidates,
                max_dim=valis_res, max_nr_dim=nr_res,
                warper_type=warper_type, cross_modal=cross_modal,
                ref_crop=ref_crop, deco_crop=deco_for_valis)
            if trial is None:
                return {"success": False,
                        "error": "All preprocessor trials failed"}
            registrar, metrics, valis_results_dir, chosen_pp = trial
        else:
            valis_results_dir = tissue_dir / "valis_results"
            pp_entry = pp_candidates[0]
            extra_valis_kw = {}
            if len(pp_entry) == 5:
                pp_name, bf_cls, bf_kwargs, bf_proc_dict, extra_valis_kw = pp_entry
            elif len(pp_entry) == 4:
                pp_name, bf_cls, bf_kwargs, bf_proc_dict = pp_entry
            else:
                pp_name, bf_cls, bf_kwargs = pp_entry
                bf_proc_dict = None

            if valis_results_dir.exists():
                shutil.rmtree(valis_results_dir)

            # Support callable extra_valis_kw (lazy factory)
            if callable(extra_valis_kw):
                extra_valis_kw = extra_valis_kw()
            # Allow per-trial resolution overrides
            s_max_dim = extra_valis_kw.pop("max_image_dim_px", valis_res)
            s_max_nr = extra_valis_kw.pop(
                "max_non_rigid_registration_dim_px", nr_res)
            s_proc_dim = extra_valis_kw.pop(
                "max_processed_image_dim_px", s_max_dim)
            s_masks = extra_valis_kw.pop("create_masks", False)

            registrar = registration.Valis(
                str(valis_dir), str(valis_results_dir),
                max_image_dim_px=s_max_dim,
                max_processed_image_dim_px=s_proc_dim,
                max_non_rigid_registration_dim_px=s_max_nr,
                non_rigid_registrar_cls=_make_warper(warper_type,
                                                      cross_modal=cross_modal),
                create_masks=s_masks,
                imgs_ordered=True,
                reference_img_f="01_ref.png",
                align_to_reference=True,
                **extra_valis_kw,
            )
            try:
                single_kwargs = {}
                if bf_proc_dict is not None:
                    single_kwargs["processor_dict"] = bf_proc_dict
                else:
                    single_kwargs["brightfield_processing_cls"] = bf_cls
                    single_kwargs["brightfield_processing_kwargs"] = bf_kwargs or {}
                registrar.register(**single_kwargs)
            except Exception as reg_error:
                logger.warning(f"    VALIS register() raised: {reg_error}")
            summary_csv = (valis_results_dir / "valis_temp" / "data" /
                           "valis_temp_summary.csv")
            metrics = _read_valis_metrics(summary_csv)
            chosen_pp = pp_name

        original_D = metrics.get("original_D") or 0
        rigid_D = metrics.get("rigid_D") or 0
        non_rigid_D = metrics.get("non_rigid_D") or 0
        best_method = metrics.get("best_method", "rigid")
        pp_tag = f" [{chosen_pp}]" if chosen_pp else ""
        logger.info(f"    VALIS{pp_tag}: original_D={original_D:.1f}, "
                    f"rigid_D={rigid_D:.1f}, non_rigid_D={non_rigid_D:.1f}, "
                    f"best={best_method}")

        # ── Rigid quality gate (single-preprocessor path only) ─────
        # If rigid destroyed alignment and we didn't go through trials
        # (which already have their own rigid gate), re-run with
        # do_rigid=False to let non-rigid work from pre-aligned pose.
        rigid_destroyed = (rigid_D > 0 and original_D > 0
                           and rigid_D > original_D * 1.1)
        if rigid_destroyed and len(pp_candidates) <= 1:
            logger.warning(
                f"    Rigid DESTROYED alignment "
                f"(rigid_D={rigid_D:.1f} > original_D={original_D:.1f}), "
                f"re-running with do_rigid=False")
            _cleanup_gpu_memory()
            if valis_results_dir.exists():
                shutil.rmtree(valis_results_dir)
            registrar = registration.Valis(
                str(valis_dir), str(valis_results_dir),
                max_image_dim_px=valis_res,
                max_processed_image_dim_px=valis_res,
                max_non_rigid_registration_dim_px=nr_res,
                non_rigid_registrar_cls=_make_warper(warper_type,
                                                      cross_modal=cross_modal),
                create_masks=False,
                imgs_ordered=True,
                reference_img_f="01_ref.png",
                align_to_reference=True,
                do_rigid=False,
            )
            try:
                retry_single_kwargs = {}
                if bf_proc_dict is not None:
                    retry_single_kwargs["processor_dict"] = bf_proc_dict
                else:
                    retry_single_kwargs["brightfield_processing_cls"] = bf_cls
                    retry_single_kwargs["brightfield_processing_kwargs"] = bf_kwargs or {}
                registrar.register(**retry_single_kwargs)
            except Exception as re_err:
                logger.warning(f"    do_rigid=False register() raised: {re_err}")
            summary_csv = (valis_results_dir / "valis_temp" / "data" /
                           "valis_temp_summary.csv")
            metrics_nr = _read_valis_metrics(summary_csv)
            nr_D_new = metrics_nr.get("non_rigid_D") or float("inf")
            if nr_D_new < rigid_D:
                logger.info(f"    do_rigid=False improved: "
                            f"non_rigid_D={nr_D_new:.1f} < rigid_D={rigid_D:.1f}")
                metrics = metrics_nr
                original_D = metrics.get("original_D") or 0
                rigid_D = metrics.get("rigid_D") or 0
                non_rigid_D = metrics.get("non_rigid_D") or 0
                best_method = metrics.get("best_method", "non_rigid")
            else:
                logger.info(f"    do_rigid=False did not help "
                            f"(nrD={nr_D_new:.1f}), keeping original")

        slide_list = list(registrar.slide_dict.values())
        if len(slide_list) < 2:
            return {"success": False, "error": "VALIS found fewer than 2 slides"}
        ref_slide, deco_slide = slide_list[0], slide_list[1]

        H_ref_to_deco = None
        h_verif_err = h_verif_max = None
        use_nr_for_H = best_method == "non_rigid"
        try:
            H_ref_to_deco = _compute_ref_to_deco_H(
                ref_slide, deco_slide,
                kwargs["ref_crop_info"], kwargs["deco_crop_info"],
                use_non_rigid=use_nr_for_H,
                pre_align_dx=pre_align_dx, pre_align_dy=pre_align_dy)

            ref_contour = kwargs.get("ref_contour")
            deco_contour = kwargs.get("deco_contour")
            ref_sc = kwargs["ref_scale"]
            deco_sc = kwargs["deco_scale"]
            n_sample = 10

            if (ref_contour is not None and deco_contour is not None
                    and len(ref_contour) >= n_sample):
                idx = np.linspace(0, len(ref_contour) - 1, n_sample, dtype=int)
                ref_pts_t = ref_contour[idx].reshape(-1, 2).astype(np.float64)
                ref_pts_f = ref_pts_t * ref_sc
                proj = (H_ref_to_deco @ np.hstack(
                    [ref_pts_f, np.ones((n_sample, 1))]).T).T[:, :2]
                deco_pts_f = (deco_contour.reshape(-1, 2).astype(np.float64)
                              * deco_sc)
                errors = [np.sqrt(np.sum((deco_pts_f - p) ** 2, axis=1)).min()
                          for p in proj]
                errors = np.array(errors)
                h_verif_err = float(np.mean(errors))
                h_verif_max = float(np.max(errors))
                logger.info(f"    H verification ({n_sample}-pt): "
                            f"mean={h_verif_err:.0f}px, max={h_verif_max:.0f}px")
            else:
                rci = kwargs["ref_crop_info"]
                dci = kwargs["deco_crop_info"]
                rcx = rci["full_origin"][0] + rci["full_size"][0] / 2.0
                rcy = rci["full_origin"][1] + rci["full_size"][1] / 2.0
                dcx = dci["full_origin"][0] + dci["full_size"][0] / 2.0
                dcy = dci["full_origin"][1] + dci["full_size"][1] / 2.0
                mapped = H_ref_to_deco @ np.array([rcx, rcy, 1.0])
                h_verif_err = float(np.sqrt(
                    (mapped[0] - dcx) ** 2 + (mapped[1] - dcy) ** 2))
                logger.info(f"    H verification (centroid): err={h_verif_err:.0f}px")
        except Exception as h_err:
            h_verif_err = None
            logger.warning(f"    Failed to compute H: {h_err}")

        # If the CSV was missing (all D=0, best=original) but H computation
        # succeeded, the rigid registration IS functional — just the summary
        # wasn't written (e.g. SimpleElastix non-rigid crashed mid-way).
        valis_totally_failed = (original_D == 0 and rigid_D == 0
                                and non_rigid_D == 0)
        # h_err compares VALIS H vs global H — NOT ground truth.
        # A high value is expected: per-tissue VALIS refines the global
        # alignment. Use VALIS D metrics for quality gating, not h_err.
        h_err_too_high = (h_verif_err is not None and h_verif_err > 100)
        if h_err_too_high:
            logger.info(
                f"    H differs from global by {h_verif_err:.0f}px "
                f"(expected for per-tissue refinement)")
        if (best_method == "original" and H_ref_to_deco is not None
                and original_D == 0 and rigid_D == 0):
            best_method = "rigid"
            metrics["best_method"] = "rigid"
            logger.info("    Metrics CSV missing but H computed successfully; "
                        "upgrading to rigid")

        use_non_rigid = best_method == "non_rigid"
        h_ref, w_ref = ref_crop.shape[:2]
        h_deco, w_deco = deco_crop.shape[:2]
        deco_tinted = _gray_to_green(deco_crop)

        h_out, w_out = max(h_ref, h_deco), max(w_ref, w_deco)

        def _pad(img, th, tw):
            h_, w_ = img.shape[:2]
            pt, pb = (th - h_) // 2, th - h_ - (th - h_) // 2
            pl, pr = (tw - w_) // 2, tw - w_ - (tw - w_) // 2
            return cv2.copyMakeBorder(img, pt, pb, pl, pr,
                                      cv2.BORDER_CONSTANT, value=(255, 255, 255))

        ref_padded = _pad(ref_crop, h_out, w_out)
        deco_padded = _pad(deco_tinted, h_out, w_out)
        blend_before = cv2.addWeighted(ref_padded, 0.5, deco_padded, 0.5, 0)
        cv2.imwrite(str(debug_dir / "blend_BEFORE_valis.png"),
                    cv2.cvtColor(blend_before, cv2.COLOR_RGB2BGR))

        deco_warped = ref_warped = None
        warp_method = "none"
        skip_warp = valis_totally_failed
        fallback_anchor_H = kwargs.get("anchor_H")

        # Primary overlay: use H_ref_to_deco (includes non-rigid) to warp
        # DECO crop into REF crop space.  H maps REF-fullres → DECO-fullres,
        # so we compose:  DECO-crop → DECO-full → H_inv → REF-full → REF-crop.
        if not skip_warp and H_ref_to_deco is not None:
            try:
                rci = kwargs["ref_crop_info"]
                dci = kwargs["deco_crop_info"]
                rox, roy = rci["full_origin"]
                dox, doy = dci["full_origin"]
                rds = rci["downsample"]
                dds = dci["downsample"]
                # DECO crop → DECO full-res
                T_deco = np.array([[dds, 0, dox],
                                   [0, dds, doy],
                                   [0,  0,  1]], dtype=np.float64)
                # REF full-res → REF crop
                T_ref_inv = np.array([[1/rds, 0, -rox/rds],
                                      [0, 1/rds, -roy/rds],
                                      [0,  0,     1]], dtype=np.float64)
                H_inv = np.linalg.inv(H_ref_to_deco)
                # Compose: DECO-crop → DECO-full → REF-full → REF-crop
                M_blend = T_ref_inv @ H_inv @ T_deco
                deco_warped = cv2.warpAffine(
                    deco_tinted, M_blend[:2, :].astype(np.float64),
                    (w_ref, h_ref),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(255, 255, 255))
                ref_warped = ref_crop
                warp_method = "H_ref_to_deco"
                logger.info(f"    Overlay: using H_ref_to_deco (non-rigid)")
            except Exception as h_err2:
                logger.warning(f"    H overlay failed: {h_err2}")
                deco_warped = None

        if deco_warped is None and fallback_anchor_H is not None:
            # Per-tissue VALIS failed — use global H to pre-align DECO crop
            # onto REF crop space for a meaningful overlay
            try:
                rci = kwargs["ref_crop_info"]
                dci = kwargs["deco_crop_info"]
                rox, roy = rci["full_origin"]
                dox, doy = dci["full_origin"]
                rds = rci["downsample"]
                dds = dci["downsample"]
                # Build a local affine: shift DECO crop so its content aligns
                # with REF crop using the known global H
                ref_cx = rox + rci["full_size"][0] / 2.0
                ref_cy = roy + rci["full_size"][1] / 2.0
                proj_d = fallback_anchor_H @ np.array([ref_cx, ref_cy, 1.0])
                dx_shift = (proj_d[0] - (dox + dci["full_size"][0] / 2.0)) / dds
                dy_shift = (proj_d[1] - (doy + dci["full_size"][1] / 2.0)) / dds
                M_shift = np.float32([[1, 0, -dx_shift], [0, 1, -dy_shift]])
                deco_shifted = cv2.warpAffine(
                    deco_tinted, M_shift, (w_ref, h_ref),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(255, 255, 255))
                deco_warped = deco_shifted
                ref_warped = ref_crop
                warp_method = "anchor_H_shift"
                logger.info(f"    Overlay: using anchor_H shift "
                            f"(dx={-dx_shift:.1f}, dy={-dy_shift:.1f})")
            except Exception as shift_err:
                logger.warning(f"    anchor_H overlay shift failed: {shift_err}")
                deco_warped = None

        if deco_warped is None:
            deco_warped = _pad(deco_tinted, h_out, w_out)
            ref_warped = _pad(ref_crop, h_out, w_out)

        if ref_warped.shape[:2] != deco_warped.shape[:2]:
            th2 = min(ref_warped.shape[0], deco_warped.shape[0])
            tw2 = min(ref_warped.shape[1], deco_warped.shape[1])
            ref_warped = ref_warped[:th2, :tw2]
            deco_warped = deco_warped[:th2, :tw2]

        blend = cv2.addWeighted(ref_warped, 0.5, deco_warped, 0.5, 0)
        cv2.imwrite(str(debug_dir / "blend_overlay_fullres.png"),
                    cv2.cvtColor(blend, cv2.COLOR_RGB2BGR))

        # Copy VALIS overlaps from the winning trial to debug dir
        overlap_dir = valis_results_dir / "valis_temp" / "overlaps"
        if not overlap_dir.exists() and chosen_pp:
            # Use the winning trial's overlap dir specifically
            winner_ov = tissue_dir / f"_trial_{chosen_pp}" / "valis_temp" / "overlaps"
            if winner_ov.exists():
                overlap_dir = winner_ov
        if not overlap_dir.exists():
            # Fallback: any trial with overlaps
            for trial_d in tissue_dir.glob("_trial_*/valis_temp/overlaps"):
                if trial_d.exists():
                    overlap_dir = trial_d
                    break
        if overlap_dir.exists():
            for ov_file in overlap_dir.glob("*.png"):
                try:
                    shutil.copy2(str(ov_file), str(debug_dir / ov_file.name))
                except Exception:
                    pass
        rigid_ov = overlap_dir / "valis_temp_rigid_overlap.png"
        nr_ov = overlap_dir / "valis_temp_non_rigid_overlap.png"
        overlay_path = None
        use_method = best_method
        if best_method == "non_rigid" and nr_ov.exists():
            overlay_path = str(nr_ov)
        elif rigid_ov.exists():
            overlay_path, use_method = str(rigid_ov), "rigid"
        elif nr_ov.exists():
            overlay_path, use_method = str(nr_ov), "non_rigid"

        # ── Pass 2: ROI point warping using VALIS transforms ──
        warped_rois = []
        roi_points = kwargs.get("roi_points_fullres", [])

        # Quality gate: use the VALIS D metrics, not pixel thresholds.
        # Registration is valid when VALIS found features and rigid improved
        # alignment. non-rigid is only used when it's genuinely better than rigid.
        registration_valid = best_method in ("rigid", "non_rigid")
        if registration_valid and original_D > 0 and rigid_D / original_D > 0.7:
            registration_valid = False
            logger.warning(
                f"    Rigid barely improved alignment "
                f"(rD/oD={rigid_D/original_D:.2f}); skipping ROI warp")

        use_nr = (best_method == "non_rigid"
                  and non_rigid_D > 0
                  and non_rigid_D <= rigid_D * 1.5)
        if best_method == "non_rigid" and not use_nr:
            logger.info(f"    ROI warp: falling back to rigid "
                        f"(nrD={non_rigid_D:.1f} >> rD={rigid_D:.1f})")

        pass2_warps = []
        fallback_anchor_H = kwargs.get("anchor_H")
        use_anchor_fallback = (fallback_anchor_H is not None
                               and (valis_totally_failed
                                    or not registration_valid))

        if roi_points and use_anchor_fallback:
            reason = ("totally failed" if valis_totally_failed
                      else "bad H" if h_err_too_high
                      else "registration invalid")
            logger.info(f"    Per-tissue VALIS {reason} — using anchor_H for ROI warp")
            for roi_info in roi_points:
                ridx = roi_info["roi_idx"]
                pts_full = roi_info["coords"]
                pts_arr = np.array(pts_full, dtype=np.float64)
                ones = np.ones((pts_arr.shape[0], 1))
                deco_pts_fullres = (
                    fallback_anchor_H @ np.hstack([pts_arr, ones]).T
                ).T[:, :2]
                pass2_warps.append({
                    "roi_idx": ridx,
                    "pts_full": pts_full,
                    "deco_pts_fullres": deco_pts_fullres,
                    "warp_source": "anchor_H",
                })
                logger.info(f"    anchor_H warped ROI {ridx} "
                            f"({len(pts_full)} pts)")

        elif roi_points and registration_valid:
            rci = kwargs["ref_crop_info"]
            dci = kwargs["deco_crop_info"]
            rox, roy = rci["full_origin"]
            rds = rci["downsample"]
            dox, doy = dci["full_origin"]
            dds = dci["downsample"]

            # ── Warp all ROIs using per-tissue VALIS transforms ──
            for roi_info in roi_points:
                ridx = roi_info["roi_idx"]
                pts_full = roi_info["coords"]
                crop_pts = np.column_stack([
                    (pts_full[:, 0] - rox) / rds,
                    (pts_full[:, 1] - roy) / rds])
                try:
                    warped_crop = ref_slide.warp_xy_from_to(
                        crop_pts, deco_slide, non_rigid=use_nr)
                    deco_pts_fullres = np.column_stack([
                        (warped_crop[:, 0] + pre_align_dx) * dds + dox,
                        (warped_crop[:, 1] + pre_align_dy) * dds + doy])
                    pass2_warps.append({
                        "roi_idx": ridx,
                        "pts_full": pts_full,
                        "deco_pts_fullres": deco_pts_fullres,
                        "warp_source": "full_tissue_valis",
                    })
                except Exception as wr_err:
                    logger.warning(f"    ROI {ridx} warp failed: {wr_err}")

            logger.info(f"    Warped {len(pass2_warps)}/{len(roi_points)} ROIs")

        elif roi_points:
            logger.warning("    Skipping native ROI warp: registration invalid")

        for w in pass2_warps:
            warped_rois.append({
                "roi_idx": w["roi_idx"],
                "deco_coords_fullres": w["deco_pts_fullres"].tolist(),
                "warp_method": w.get("warp_source", "unknown"),
            })

        effective_method = ("anchor_H_fallback" if use_anchor_fallback
                            else f"valis_{use_method}")
        result_dict = {
            "success": True, "method": effective_method,
            "warp_method": warp_method, "overlay_path": overlay_path,
            "metrics": metrics,
            "H_ref_to_deco": (H_ref_to_deco.tolist()
                              if H_ref_to_deco is not None else None),
            "h_verification_error_px": (float(h_verif_err)
                                        if h_verif_err is not None else None),
            "h_verification_max_px": (float(h_verif_max)
                                      if h_verif_max is not None else None),
            "warped_rois": warped_rois,
            "roi_warp_source": ("anchor_H" if use_anchor_fallback
                                else "valis"),
        }
        if chosen_pp:
            result_dict["chosen_preprocessor"] = chosen_pp
        return result_dict

    except Exception as e:
        logger.error(f"    _run_valis_on_pair failed: {e}")
        return {"success": False, "error": str(e)}
    finally:
        # Free registrar and all VALIS internals to reclaim memory
        try:
            _cleanup_valis_registrar(registrar)
            del registrar
        except Exception:
            pass
        _cleanup_gpu_memory()
        gc.collect()


# ═══════════════════════════════════════════════════════════════════════════
# ROI parsing from XML / JSON
# ═══════════════════════════════════════════════════════════════════════════

def _is_json_annotation(path: Path) -> bool:
    return path.suffix.lower() == ".json"


def _parse_roi_centroids(annotation_path: Path, ref_scale: float
                         ) -> List[Tuple[float, float]]:
    if not annotation_path.exists():
        return []

    if _is_json_annotation(annotation_path):
        return _parse_roi_centroids_json(annotation_path, ref_scale)

    tree = ET.parse(str(annotation_path))
    centroids = []
    for fov in tree.getroot().findall(".//FOV"):
        coords = []
        points = fov.find("POINTS")
        if points is not None:
            for pt in points.findall("POINT"):
                if pt.text:
                    x, y = pt.text.split(",")
                    coords.append((float(x), float(y)))
        if len(coords) >= 3:
            cx = sum(c[0] for c in coords) / len(coords)
            cy = sum(c[1] for c in coords) / len(coords)
            centroids.append((cx / ref_scale, cy / ref_scale))
    return centroids


def _parse_roi_centroids_json(json_path: Path, ref_scale: float
                              ) -> List[Tuple[float, float]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rois = (data.get("ROIContainer", {}) or {}).get("ROIs", []) or []
    centroids = []
    for roi in rois:
        coords = roi.get("ROICoordinate", [])
        if len(coords) < 3:
            continue
        cx = sum(c[0] for c in coords) / len(coords)
        cy = sum(c[1] for c in coords) / len(coords)
        centroids.append((cx / ref_scale, cy / ref_scale))
    return centroids


def _parse_rois_full(annotation_path: Path) -> List[Dict]:
    """Parse full ROI coordinates from XML or JSON (REF full-res pixel space).

    Returns list of dicts with roi_idx, coords (Nx2 ndarray), centroid, label.
    """
    if not annotation_path or not Path(annotation_path).exists():
        return []

    if _is_json_annotation(Path(annotation_path)):
        return _parse_rois_full_json(Path(annotation_path))

    tree = ET.parse(str(annotation_path))
    rois = []
    for idx, fov in enumerate(tree.getroot().findall(".//FOV")):
        coords = []
        points = fov.find("POINTS")
        if points is not None:
            for pt in points.findall("POINT"):
                if pt.text:
                    x, y = pt.text.split(",")
                    coords.append([float(x), float(y)])
        if len(coords) >= 3:
            arr = np.array(coords, dtype=np.float64)
            label = fov.findtext("TYPE", "FREEHAND")
            rois.append({
                "roi_idx": idx,
                "coords": arr,
                "centroid": (arr[:, 0].mean(), arr[:, 1].mean()),
                "label": label,
            })
    return rois


def _parse_rois_full_json(json_path: Path) -> List[Dict]:
    """Parse full ROI coordinates from JSON annotation file."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rois_raw = (data.get("ROIContainer", {}) or {}).get("ROIs", []) or []
    rois = []
    for idx, roi in enumerate(rois_raw):
        coords = roi.get("ROICoordinate", [])
        if len(coords) < 3:
            continue
        arr = np.array(coords, dtype=np.float64)
        label = roi.get("Label", "FREEHAND").strip() or "FREEHAND"
        rois.append({
            "roi_idx": idx,
            "coords": arr,
            "centroid": (arr[:, 0].mean(), arr[:, 1].mean()),
            "label": label,
        })
    return rois


def _assign_rois_to_tissue(rois, ref_bbox_fullres, ref_centroid_fullres):
    bx, by, bw, bh = ref_bbox_fullres
    return [r for r in rois
            if bx <= r["centroid"][0] <= bx + bw
            and by <= r["centroid"][1] <= by + bh]


def _preassign_rois_to_tissues(all_rois, all_matches, ref_scale):
    """Assign each ROI to exactly one tissue — the one whose bbox center is
    closest. Returns dict mapping pair_idx -> list of ROI dicts."""
    tissue_bboxes = []
    for pair_idx, (ref_r, _, _, _) in enumerate(all_matches):
        bx, by, bw, bh = ref_r.bbox
        fx, fy = bx * ref_scale, by * ref_scale
        fw, fh = bw * ref_scale, bh * ref_scale
        tissue_bboxes.append((pair_idx, fx, fy, fw, fh))

    assignment: Dict[int, List] = {i: [] for i in range(len(all_matches))}
    for roi in all_rois:
        cx, cy = roi["centroid"]
        best_idx, best_dist = None, float("inf")
        for pair_idx, fx, fy, fw, fh in tissue_bboxes:
            if fx <= cx <= fx + fw and fy <= cy <= fy + fh:
                tcx, tcy = fx + fw / 2, fy + fh / 2
                d = math.sqrt((cx - tcx) ** 2 + (cy - tcy) ** 2)
                if d < best_dist:
                    best_dist = d
                    best_idx = pair_idx
        if best_idx is not None:
            assignment[best_idx].append(roi)
    return assignment


def _filter_ref_by_rois(ref_regions, roi_centroids, margin_pct=0.3):
    if not roi_centroids:
        return ref_regions
    kept = []
    for r in ref_regions:
        bx, by, bw, bh = r.bbox
        mx, my = bw * margin_pct, bh * margin_pct
        if any((bx - mx) <= cx <= (bx + bw + mx)
               and (by - my) <= cy <= (by + bh + my)
               for cx, cy in roi_centroids):
            kept.append(r)
    return kept


def _create_synthetic_tissues_from_orphan_rois(
        all_rois_full, ref_regions, ref_scale, ref_thumb,
        margin_px=200, ref_mask=None):
    """Create synthetic TissueRegion entries for ROIs not covered by any
    detected tissue.

    When small tissue fragments are missed by saturation-based detection,
    annotated ROIs on those fragments have no tissue to be assigned to and
    are silently dropped.  This function groups orphaned ROIs, builds a
    bounding box (in thumbnail space) around each group, and creates a
    synthetic TissueRegion so the per-tissue VALIS pipeline processes them.

    Parameters
    ----------
    margin_px : int
        Padding around the ROI bbox in thumbnail pixels.  A generous margin
        ensures VALIS has enough surrounding context for registration.
    ref_mask : np.ndarray or None
        Binary tissue mask in thumbnail space.  When provided, an ROI is
        considered orphaned if its centroid falls on a non-tissue pixel
        (mask == 0).  This is far more accurate than the bbox+margin
        heuristic, which can falsely claim coverage when large tissue
        bboxes overlap nearby small fragments.
    """
    if not all_rois_full:
        return []

    th, tw = ref_thumb.shape[:2]

    # Find ROIs whose centroid is NOT on any detected tissue
    orphans = []
    for roi in all_rois_full:
        cx_full, cy_full = roi["centroid"]
        cx_t, cy_t = cx_full / ref_scale, cy_full / ref_scale

        if ref_mask is not None:
            # Pixel-level check: is the ROI centroid on a detected tissue?
            cx_int = int(round(cx_t))
            cy_int = int(round(cy_t))
            on_tissue = (0 <= cy_int < th and 0 <= cx_int < tw
                         and ref_mask[cy_int, cx_int] > 0)
            if not on_tissue:
                orphans.append(roi)
        else:
            # Fallback: bbox + 30% margin check (legacy behaviour)
            covered = False
            for r in ref_regions:
                bx, by, bw, bh = r.bbox
                mx, my = bw * 0.3, bh * 0.3
                if (bx - mx) <= cx_t <= (bx + bw + mx) and \
                   (by - my) <= cy_t <= (by + bh + my):
                    covered = True
                    break
            if not covered:
                orphans.append(roi)

    if not orphans:
        return []

    logger.info(f"    {len(orphans)} orphaned ROIs (not inside any detected tissue)")

    # Group nearby orphans together (simple single-linkage using ROI bboxes)
    # Each group becomes one synthetic tissue.
    used = [False] * len(orphans)
    groups: List[List[int]] = []
    cluster_dist = 500.0 / ref_scale  # ~500 full-res px in thumbnail space

    for i in range(len(orphans)):
        if used[i]:
            continue
        group = [i]
        used[i] = True
        stack = [i]
        while stack:
            cur = stack.pop()
            cx_c = orphans[cur]["centroid"][0] / ref_scale
            cy_c = orphans[cur]["centroid"][1] / ref_scale
            for j in range(len(orphans)):
                if used[j]:
                    continue
                cx_j = orphans[j]["centroid"][0] / ref_scale
                cy_j = orphans[j]["centroid"][1] / ref_scale
                if math.sqrt((cx_c - cx_j) ** 2 + (cy_c - cy_j) ** 2) < cluster_dist:
                    used[j] = True
                    group.append(j)
                    stack.append(j)
        groups.append(group)

    synthetic: List[TissueRegion] = []
    next_id = max((r.id for r in ref_regions), default=-1) + 1

    for grp in groups:
        # Build a combined bbox from all ROI coords in this group
        all_pts = []
        for idx in grp:
            coords_t = orphans[idx]["coords"] / ref_scale  # to thumbnail
            all_pts.append(coords_t)
        pts = np.vstack(all_pts)
        x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
        x_max, y_max = pts[:, 0].max(), pts[:, 1].max()

        # Add margin and clamp to thumbnail bounds
        x_min = max(0, int(x_min - margin_px))
        y_min = max(0, int(y_min - margin_px))
        x_max = min(tw, int(x_max + margin_px))
        y_max = min(th, int(y_max + margin_px))
        bw, bh = x_max - x_min, y_max - y_min
        if bw < 10 or bh < 10:
            continue

        # Create a rectangular contour
        contour = np.array([
            [[x_min, y_min]], [[x_max, y_min]],
            [[x_max, y_max]], [[x_min, y_max]]
        ], dtype=np.int32)
        cx = x_min + bw / 2.0
        cy = y_min + bh / 2.0

        region = TissueRegion(
            id=next_id, contour=contour,
            bbox=(x_min, y_min, bw, bh),
            centroid=(cx, cy), area=float(bw * bh))
        synthetic.append(region)
        roi_ids = [orphans[idx]["roi_idx"] for idx in grp]
        logger.info(f"    Synthetic tissue T{next_id} for orphaned ROIs "
                    f"{roi_ids}: bbox=({x_min},{y_min},{bw},{bh})")
        next_id += 1

    return synthetic


def _project_ref_bbox_to_deco(ref_bbox, ref_scale, deco_scale, anchor_H,
                              ref_contour=None, global_pass_result=None):
    if ref_contour is not None and len(ref_contour) >= 3:
        pts_thumb = np.asarray(ref_contour, dtype=np.float64).reshape(-1, 2)
        pts_full = pts_thumb * float(ref_scale)
    else:
        rx, ry, rw, rh = ref_bbox
        pts_full = np.array([
            [rx * ref_scale, ry * ref_scale],
            [(rx + rw) * ref_scale, ry * ref_scale],
            [(rx + rw) * ref_scale, (ry + rh) * ref_scale],
            [rx * ref_scale, (ry + rh) * ref_scale],
        ], dtype=np.float64)

    proj = _warp_points_with_global_pass(
        pts_full, global_pass_result, ref_scale, deco_scale)
    if proj is None or not np.isfinite(proj).all():
        proj = (anchor_H @ np.hstack([pts_full, np.ones((len(pts_full), 1))]).T).T[:, :2]
    dx = proj[:, 0].min() / deco_scale
    dy = proj[:, 1].min() / deco_scale
    dw = (proj[:, 0].max() - proj[:, 0].min()) / deco_scale
    dh = (proj[:, 1].max() - proj[:, 1].min()) / deco_scale
    return (int(round(dx)), int(round(dy)), int(round(dw)), int(round(dh)))


# ═══════════════════════════════════════════════════════════════════════════
# Single tissue-pair alignment
# ═══════════════════════════════════════════════════════════════════════════

def _align_one_pair(ref_svs, deco_svs, output_dir, ref_r, deco_r, score,
                    pair_idx, ref_scale, deco_scale, anchor_H=None,
                    global_pass_result=None,
                    tissue_rois=None,
                    brightfield_processing_cls=None,
                    brightfield_processing_kwargs=None,
                    preprocessor_candidates=None,
                    preferred_preprocessor="",
                    valis_processing_resolution=2048):
    ref_crop, ref_crop_info = _crop_tissue(str(ref_svs), ref_r.bbox, ref_scale)
    if anchor_H is not None:
        deco_bbox = _project_ref_bbox_to_deco(
            ref_r.bbox, ref_scale, deco_scale, anchor_H,
            ref_contour=ref_r.contour,
            global_pass_result=global_pass_result)
    else:
        deco_bbox = deco_r.bbox
    deco_crop, deco_crop_info = _crop_tissue(str(deco_svs), deco_bbox, deco_scale)
    deco_crop, deco_crop_info = _equalize_crop_pair(
        ref_crop, deco_crop, deco_crop_info)

    logger.info(f"    REF crop: {ref_crop.shape[1]}x{ref_crop.shape[0]}, "
                f"origin=({ref_crop_info['full_origin'][0]}, {ref_crop_info['full_origin'][1]}), "
                f"full_size=({ref_crop_info['full_size'][0]}, {ref_crop_info['full_size'][1]}), "
                f"ds={ref_crop_info['downsample']:.2f}")
    logger.info(f"    DECO crop: {deco_crop.shape[1]}x{deco_crop.shape[0]}, "
                f"origin=({deco_crop_info['full_origin'][0]}, {deco_crop_info['full_origin'][1]}), "
                f"full_size=({deco_crop_info['full_size'][0]}, {deco_crop_info['full_size'][1]}), "
                f"ds={deco_crop_info['downsample']:.2f}")

    if anchor_H is not None:
        ref_cx = (ref_r.bbox[0] + ref_r.bbox[2] / 2.0) * ref_scale
        ref_cy = (ref_r.bbox[1] + ref_r.bbox[3] / 2.0) * ref_scale
        proj_deco = anchor_H @ np.array([ref_cx, ref_cy, 1.0])
        dci = deco_crop_info
        actual_dcx = dci["full_origin"][0] + dci["full_size"][0] / 2.0
        actual_dcy = dci["full_origin"][1] + dci["full_size"][1] / 2.0
        shift_x = proj_deco[0] - actual_dcx
        shift_y = proj_deco[1] - actual_dcy
        logger.info(f"    DECO crop shift: projected=({proj_deco[0]:.0f}, "
                    f"{proj_deco[1]:.0f}), actual_center=({actual_dcx:.0f}, "
                    f"{actual_dcy:.0f}), delta=({shift_x:.0f}, {shift_y:.0f})")

    tissue_dir = Path(output_dir) / f"tissue_{pair_idx}"
    tissue_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(tissue_dir / "ref_crop.png"),
                cv2.cvtColor(ref_crop, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(tissue_dir / "deco_crop.png"),
                cv2.cvtColor(deco_crop, cv2.COLOR_RGB2BGR))

    valis_result = {"success": False}
    if VALIS_AVAILABLE:
        valis_result = _run_valis_on_pair_safe(
            ref_crop, deco_crop, tissue_dir, pair_idx,
            ref_bbox=ref_r.bbox, deco_bbox=deco_bbox,
            ref_scale=ref_scale, deco_scale=deco_scale,
            ref_crop_info=ref_crop_info, deco_crop_info=deco_crop_info,
            ref_contour=ref_r.contour, deco_contour=deco_r.contour,
            roi_points_fullres=tissue_rois or [],
            anchor_H=anchor_H,
            brightfield_processing_cls=brightfield_processing_cls,
            brightfield_processing_kwargs=brightfield_processing_kwargs or {},
            preprocessor_candidates=preprocessor_candidates,
            preferred_preprocessor=preferred_preprocessor,
            valis_processing_resolution=valis_processing_resolution)
        # Free crops immediately — subprocess reads from disk, we no longer need them
        del ref_crop, deco_crop
        valis_result["match_score"] = score
        valis_result["ref_tissue_id"] = ref_r.id
        valis_result["deco_tissue_id"] = deco_r.id

        # ── Quality gate: fall back to global anchor_H if tissue VALIS
        #    produced a worse alignment than the global pass already had.
        #    The global VALIS (blend_BEFORE_valis) is often already good;
        #    tissue-level VALIS should only refine, never degrade.
        h_err = valis_result.get("h_verification_error_px", 0) or 0
        MAX_ACCEPTABLE_H_ERR = 200.0  # px in full-res DECO space
        if h_err > MAX_ACCEPTABLE_H_ERR and anchor_H is not None:
            logger.warning(
                f"    Tissue {pair_idx}: h_verification_error={h_err:.1f}px > "
                f"{MAX_ACCEPTABLE_H_ERR}px — tissue VALIS degraded alignment, "
                f"falling back to global anchor_H")
            valis_result["H_ref_to_deco"] = anchor_H.tolist()
            valis_result["method"] = "global_anchor_fallback"
            valis_result["h_verification_error_px"] = None  # recomputed later
            # Re-warp ROIs using anchor_H
            if tissue_rois:
                warped = []
                for roi_info in tissue_rois:
                    pts = np.array(roi_info["coords"], dtype=np.float64)
                    ones = np.ones((pts.shape[0], 1))
                    pts_h = np.hstack([pts, ones])
                    warped_pts = (anchor_H @ pts_h.T).T[:, :2]
                    warped.append({
                        "roi_idx": roi_info["roi_idx"],
                        "deco_coords_fullres": warped_pts.tolist(),
                    })
                valis_result["warped_rois"] = warped

    transform_entry = {
        "tissue_idx": pair_idx,
        "ref_tissue_id": ref_r.id,
        "deco_tissue_id": deco_r.id,
        "ref_bbox_fullres": [
            ref_crop_info["full_origin"][0], ref_crop_info["full_origin"][1],
            ref_crop_info["full_size"][0], ref_crop_info["full_size"][1]],
        "H_ref_to_deco": valis_result.get("H_ref_to_deco"),
        "warped_rois": valis_result.get("warped_rois", []),
        "ref_centroid_fullres": [
            ref_r.centroid[0] * ref_scale, ref_r.centroid[1] * ref_scale],
        "deco_centroid_fullres": [
            deco_r.centroid[0] * deco_scale, deco_r.centroid[1] * deco_scale],
        "h_verification_error_px": valis_result.get("h_verification_error_px"),
        "method": valis_result.get("method"),
        "metrics": valis_result.get("metrics"),
    }
    if valis_result.get("chosen_preprocessor"):
        transform_entry["chosen_preprocessor"] = valis_result["chosen_preprocessor"]
    return valis_result, transform_entry


# ═══════════════════════════════════════════════════════════════════════════
# GeoJSON output generation
# ═══════════════════════════════════════════════════════════════════════════

def _transform_roi_with_H(coords, H):
    pts = np.array(coords, dtype=np.float64)
    ones = np.ones((pts.shape[0], 1))
    transformed = (H @ np.hstack([pts, ones]).T).T
    return transformed[:, :2].tolist()


def _filter_h_tissues(tissues):
    """Remove tissues with clearly bad H matrices (excessive rotation/scale)."""
    if len(tissues) < 3:
        return tissues
    scales = []
    for t in tissues:
        H = np.array(t["H_ref_to_deco"])
        scales.append(math.sqrt(H[0, 0] ** 2 + H[1, 0] ** 2))
    median_s = np.median(scales)
    good = []
    for t, sx in zip(tissues, scales):
        H = np.array(t["H_ref_to_deco"])
        rot = abs(math.degrees(math.atan2(-H[1, 0], H[0, 0])))
        dev = abs(sx - median_s) / median_s
        if rot > 10 or dev > 0.15:
            logger.info(f"  Excluding tissue {t['tissue_idx']} from fallback "
                        f"(scale_dev={dev:.1%}, rot={rot:.1f}°)")
        else:
            good.append(t)
    return good


def _compute_global_fallback_H(tissues):
    ref_pts = np.array([t["ref_centroid_fullres"] for t in tissues], dtype=np.float64)
    deco_pts = np.array([t["deco_centroid_fullres"] for t in tissues], dtype=np.float64)
    if len(ref_pts) >= 3:
        M, inl = cv2.estimateAffine2D(ref_pts, deco_pts, method=cv2.RANSAC)
        if M is not None:
            return np.vstack([M, [0, 0, 1]])
    if len(ref_pts) >= 1:
        M, _ = cv2.estimateAffine2D(ref_pts, deco_pts, method=cv2.LMEDS)
        if M is not None:
            return np.vstack([M, [0, 0, 1]])
    return np.eye(3)


def _find_tissue_for_roi(coords, tissues):
    cx = np.mean([c[0] for c in coords])
    cy = np.mean([c[1] for c in coords])
    best_t, best_d = None, float("inf")
    for t in tissues:
        bx, by, bw, bh = t["ref_bbox_fullres"]
        if bx <= cx <= bx + bw and by <= cy <= by + bh:
            tcx, tcy = bx + bw / 2, by + bh / 2
            d = math.sqrt((cx - tcx) ** 2 + (cy - tcy) ** 2)
            if d < best_d:
                best_d, best_t = d, t
    if best_t is not None:
        return best_t
    for t in tissues:
        rc = t["ref_centroid_fullres"]
        d = math.sqrt((cx - rc[0]) ** 2 + (cy - rc[1]) ** 2)
        if d < best_d:
            best_d, best_t = d, t
    return best_t


# ═══════════════════════════════════════════════════════════════════════════
# Per-ROI cascade refinement (cross-modal: H&E REF vs unstained DECO)
# ═══════════════════════════════════════════════════════════════════════════

def _extract_roi_region(svs_path, bbox_fullres, padding_factor=0.3,
                         target_max=768):
    """Extract a region from an SVS slide around a bbox.

    Returns (image_rgb, actual_bbox, scale_x, scale_y) or (None,)*4.
    actual_bbox = (x, y, w, h) of the padded region in full-res coords.
    scale_x/y  = pixels_in_image / pixels_in_fullres.
    """
    try:
        slide = openslide.OpenSlide(str(svs_path))
        bx, by, bw, bh = [int(v) for v in bbox_fullres]
        pad_w = int(bw * padding_factor)
        pad_h = int(bh * padding_factor)
        rx = max(0, bx - pad_w)
        ry = max(0, by - pad_h)
        rw = bw + 2 * pad_w
        rh = bh + 2 * pad_h
        # Clamp to slide dimensions
        sw, sh = slide.dimensions
        rw = min(rw, sw - rx)
        rh = min(rh, sh - ry)
        if rw < 20 or rh < 20:
            slide.close()
            return None, None, None, None
        # Read at level 0, then downsample if too large
        ds = max(1, max(rw, rh) // target_max)
        level = 0
        for lv in range(slide.level_count):
            if slide.level_downsamples[lv] <= ds:
                level = lv
            else:
                break
        level_ds = slide.level_downsamples[level]
        read_w = int(rw / level_ds)
        read_h = int(rh / level_ds)
        region = slide.read_region((rx, ry), level, (read_w, read_h))
        slide.close()
        img = np.array(region.convert("RGB"))
        sx = read_w / rw  # img pixels per full-res pixel
        sy = read_h / rh
        return img, (rx, ry, rw, rh), sx, sy
    except Exception as e:
        logger.debug(f"_extract_roi_region failed: {e}")
        return None, None, None, None


def _normalize_crossmodal(image_rgb):
    """Convert image to stain-invariant enhanced grayscale for cross-modal matching.
    Lab L-channel + bilateral filter + CLAHE + unsharp mask."""
    if image_rgb is None or image_rgb.size == 0:
        return image_rgb
    if len(image_rgb.shape) == 2:
        gray = image_rgb.copy()
    elif image_rgb.shape[2] == 4:
        gray = cv2.cvtColor(image_rgb[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2Lab)
        gray = lab[:, :, 0]
    gray = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(6, 6))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=2.0)
    enhanced = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
    return enhanced


def _polygon_mask_for_crop(coords_fullres, crop_bbox, sx, sy, img_shape,
                            dilation_px=8):
    """Create a binary mask of a polygon within a crop region.
    coords_fullres: Nx2 array in full-res pixel space.
    crop_bbox: (rx, ry, rw, rh) of the crop in full-res space.
    sx, sy: scale factors (img pixels per full-res pixel).
    img_shape: (H, W) of the image.
    Returns uint8 mask (0 or 255) or None.
    """
    rx, ry, rw, rh = crop_bbox
    pts = np.array(coords_fullres, dtype=np.float64)
    pts_img = np.column_stack([
        (pts[:, 0] - rx) * sx,
        (pts[:, 1] - ry) * sy,
    ]).astype(np.int32)
    mask = np.zeros(img_shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts_img], 255)
    if dilation_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (dilation_px * 2 + 1, dilation_px * 2 + 1))
        mask = cv2.dilate(mask, k, iterations=1)
    return mask if np.any(mask > 0) else None


def _refine_roi_canny_shift_crossmodal(
    ref_svs_path, deco_svs_path,
    ref_coords_fullres, deco_coords_fullres,
    search_padding=0.7, tpl_padding=0.15,
    max_shift_px=300.0, min_confidence=0.10,
    debug_dir=None,
):
    """Cross-modal Canny edge shift: find best translation of REF edge template
    within DECO edge search area. Works across modalities because Canny edges
    are structural, not stain-dependent.

    Returns (dx_fullres, dy_fullres, confidence) or None.
    """
    try:
        ref_pts = np.array(ref_coords_fullres, dtype=np.float64)
        deco_pts = np.array(deco_coords_fullres, dtype=np.float64)
        ref_bbox = (ref_pts[:, 0].min(), ref_pts[:, 1].min(),
                    ref_pts[:, 0].ptp(), ref_pts[:, 1].ptp())
        deco_bbox = (deco_pts[:, 0].min(), deco_pts[:, 1].min(),
                     deco_pts[:, 0].ptp(), deco_pts[:, 1].ptp())

        # Extract search region from DECO (generous padding)
        deco_img, deco_cb, deco_sx, deco_sy = _extract_roi_region(
            deco_svs_path, deco_bbox, padding_factor=search_padding)
        if deco_img is None:
            return None
        deco_h, deco_w = deco_img.shape[:2]

        # Compute template size in DECO image space
        tpl_w_img = int(deco_bbox[2] * (1.0 + 2 * tpl_padding) * deco_sx)
        tpl_h_img = int(deco_bbox[3] * (1.0 + 2 * tpl_padding) * deco_sy)
        tpl_w_img = max(20, min(tpl_w_img, deco_w - 4))
        tpl_h_img = max(20, min(tpl_h_img, deco_h - 4))

        # Extract REF template (tight crop around ROI)
        ref_img, ref_cb, ref_sx, ref_sy = _extract_roi_region(
            ref_svs_path, ref_bbox, padding_factor=tpl_padding)
        if ref_img is None:
            return None
        # Resize REF template to match DECO pixel scale
        ref_img = cv2.resize(ref_img, (tpl_w_img, tpl_h_img),
                             interpolation=cv2.INTER_LANCZOS4)
        ref_sx_adj = tpl_w_img / ref_cb[2]
        ref_sy_adj = tpl_h_img / ref_cb[3]

        # Normalize and compute Canny edges
        # Lower thresholds to capture more tissue structure across modalities
        ref_norm = _normalize_crossmodal(ref_img)
        deco_norm = _normalize_crossmodal(deco_img)
        ref_edges = cv2.Canny(ref_norm, 20, 80)
        deco_edges = cv2.Canny(deco_norm, 20, 80)

        # Thicker dilation for cross-modal — edges don't align pixel-perfectly
        # across stain domains, so need wider tolerance
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        ref_edges = cv2.dilate(ref_edges, k, iterations=1)
        deco_edges = cv2.dilate(deco_edges, k, iterations=1)

        # Mask REF edges to ROI polygon interior
        ref_mask = _polygon_mask_for_crop(
            ref_coords_fullres, ref_cb, ref_sx_adj, ref_sy_adj,
            ref_edges.shape, dilation_px=8)
        if ref_mask is not None:
            ref_edges = cv2.bitwise_and(ref_edges, ref_mask)

        if np.count_nonzero(ref_edges) < 15 or np.count_nonzero(deco_edges) < 15:
            return None

        # Save debug images
        if debug_dir:
            try:
                os.makedirs(debug_dir, exist_ok=True)
                cv2.imwrite(os.path.join(debug_dir, "xm_canny_ref.png"), ref_edges)
                cv2.imwrite(os.path.join(debug_dir, "xm_canny_deco.png"), deco_edges)
            except Exception:
                pass

        # Template matching on edge maps
        result = cv2.matchTemplate(deco_edges, ref_edges, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val < min_confidence:
            return None

        # Compute translation offset
        tpl_h2, tpl_w2 = ref_edges.shape[:2]
        match_cx = max_loc[0] + tpl_w2 / 2.0
        match_cy = max_loc[1] + tpl_h2 / 2.0
        expected_cx = deco_w / 2.0
        expected_cy = deco_h / 2.0
        tx_img = match_cx - expected_cx
        ty_img = match_cy - expected_cy

        dx_full = tx_img / deco_sx if deco_sx > 0 else 0.0
        dy_full = ty_img / deco_sy if deco_sy > 0 else 0.0

        shift_mag = math.sqrt(dx_full ** 2 + dy_full ** 2)
        if shift_mag > max_shift_px:
            return None

        # Peak isolation for confidence
        suppress_r = max(tpl_h2, tpl_w2)
        result_sup = result.copy()
        sy1 = max(0, max_loc[1] - suppress_r)
        sy2 = min(result.shape[0], max_loc[1] + suppress_r + 1)
        sx1 = max(0, max_loc[0] - suppress_r)
        sx2 = min(result.shape[1], max_loc[0] + suppress_r + 1)
        result_sup[sy1:sy2, sx1:sx2] = -1.0
        second_val = float(np.max(result_sup)) if result_sup.size > 0 else -1.0
        peak_isolation = (max_val - second_val) / (max_val + 1e-6)
        confidence = float(max(0.0, min(1.0, 0.4 * max_val + 0.6 * peak_isolation)))

        logger.debug(f"CannyShift XM: peak={max_val:.3f} iso={peak_isolation:.3f} "
                     f"dx={dx_full:.1f} dy={dy_full:.1f} conf={confidence:.3f}")
        return (dx_full, dy_full, confidence)

    except Exception as e:
        logger.debug(f"CannyShift XM failed: {e}")
        return None


def _refine_roi_ncc_crossmodal(
    ref_svs_path, deco_svs_path,
    ref_coords_fullres, deco_coords_fullres,
    search_padding=0.7, tpl_padding=0.1,
    max_shift_px=300.0, min_ncc_peak=0.06,
    debug_dir=None,
):
    """Cross-modal enhanced NCC: masked template matching on CLAHE-enhanced
    grayscale images. More sensitive than Canny for blob/texture patterns.

    Returns (dx_fullres, dy_fullres, confidence) or None.
    """
    try:
        ref_pts = np.array(ref_coords_fullres, dtype=np.float64)
        deco_pts = np.array(deco_coords_fullres, dtype=np.float64)
        ref_bbox = (ref_pts[:, 0].min(), ref_pts[:, 1].min(),
                    ref_pts[:, 0].ptp(), ref_pts[:, 1].ptp())
        deco_bbox = (deco_pts[:, 0].min(), deco_pts[:, 1].min(),
                     deco_pts[:, 0].ptp(), deco_pts[:, 1].ptp())

        # Extract DECO search region
        deco_img, deco_cb, deco_sx, deco_sy = _extract_roi_region(
            deco_svs_path, deco_bbox, padding_factor=search_padding)
        if deco_img is None:
            return None
        deco_h, deco_w = deco_img.shape[:2]

        # Template size in DECO image space
        tpl_w_img = int(deco_bbox[2] * (1.0 + 2 * tpl_padding) * deco_sx)
        tpl_h_img = int(deco_bbox[3] * (1.0 + 2 * tpl_padding) * deco_sy)
        tpl_w_img = max(20, min(tpl_w_img, deco_w - 4))
        tpl_h_img = max(20, min(tpl_h_img, deco_h - 4))

        # Extract REF template
        ref_img, ref_cb, ref_sx, ref_sy = _extract_roi_region(
            ref_svs_path, ref_bbox, padding_factor=tpl_padding)
        if ref_img is None:
            return None
        ref_img = cv2.resize(ref_img, (tpl_w_img, tpl_h_img),
                             interpolation=cv2.INTER_LANCZOS4)
        ref_sx_adj = tpl_w_img / ref_cb[2]
        ref_sy_adj = tpl_h_img / ref_cb[3]

        # Cross-modal normalization
        ref_enhanced = _normalize_crossmodal(ref_img)
        deco_enhanced = _normalize_crossmodal(deco_img)

        # Build ROI polygon mask for masked template matching
        ref_mask = _polygon_mask_for_crop(
            ref_coords_fullres, ref_cb, ref_sx_adj, ref_sy_adj,
            ref_enhanced.shape, dilation_px=8)

        # Masked template matching
        if ref_mask is not None:
            result = cv2.matchTemplate(
                deco_enhanced, ref_enhanced, cv2.TM_CCORR_NORMED,
                mask=ref_mask)
        else:
            result = cv2.matchTemplate(
                deco_enhanced, ref_enhanced, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if debug_dir:
            try:
                os.makedirs(debug_dir, exist_ok=True)
                cv2.imwrite(os.path.join(debug_dir, "xm_ncc_ref.png"), ref_enhanced)
                cv2.imwrite(os.path.join(debug_dir, "xm_ncc_deco.png"), deco_enhanced)
                heat = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                cv2.imwrite(os.path.join(debug_dir, "xm_ncc_heatmap.png"),
                            cv2.applyColorMap(heat, cv2.COLORMAP_JET))
            except Exception:
                pass

        if max_val < min_ncc_peak:
            return None

        # Peak isolation
        tpl_h2, tpl_w2 = ref_enhanced.shape[:2]
        suppress_r = max(tpl_h2, tpl_w2)
        result_sup = result.copy()
        sy1 = max(0, max_loc[1] - suppress_r)
        sy2 = min(result.shape[0], max_loc[1] + suppress_r + 1)
        sx1 = max(0, max_loc[0] - suppress_r)
        sx2 = min(result.shape[1], max_loc[0] + suppress_r + 1)
        result_sup[sy1:sy2, sx1:sx2] = -1.0
        second_val = float(np.max(result_sup)) if result_sup.size > 0 else -1.0
        peak_isolation = (max_val - second_val) / (max_val + 1e-6)

        if peak_isolation < 0.03 and max_val < 0.40:
            return None

        ncc_scaled = float(min(1.0, max_val * 3.0))
        confidence = float(max(0.0, min(1.0, 0.35 * ncc_scaled + 0.65 * peak_isolation)))

        # Translation offset
        match_cx = max_loc[0] + tpl_w2 / 2.0
        match_cy = max_loc[1] + tpl_h2 / 2.0
        expected_cx = deco_w / 2.0
        expected_cy = deco_h / 2.0
        dx_full = (match_cx - expected_cx) / deco_sx if deco_sx > 0 else 0.0
        dy_full = (match_cy - expected_cy) / deco_sy if deco_sy > 0 else 0.0

        shift_mag = math.sqrt(dx_full ** 2 + dy_full ** 2)
        if shift_mag > max_shift_px:
            return None

        logger.debug(f"NCC XM: peak={max_val:.3f} iso={peak_isolation:.3f} "
                     f"dx={dx_full:.1f} dy={dy_full:.1f} conf={confidence:.3f}")
        return (dx_full, dy_full, confidence)

    except Exception as e:
        logger.debug(f"NCC XM failed: {e}")
        return None


def _refine_roi_sobel_ncc_crossmodal(
    ref_svs_path, deco_svs_path,
    ref_coords_fullres, deco_coords_fullres,
    search_padding=0.7, tpl_padding=0.1,
    max_shift_px=300.0,
    debug_dir=None,
):
    """Cross-modal Sobel-gradient NCC: template matching on gradient magnitude
    images. Sobel gradients capture tissue boundaries/structure and are
    stain-invariant — ideal for H&E-40x vs unstained-5x matching.

    Returns (dx_fullres, dy_fullres, confidence) or None.
    """
    try:
        ref_pts = np.array(ref_coords_fullres, dtype=np.float64)
        deco_pts = np.array(deco_coords_fullres, dtype=np.float64)
        ref_bbox = (ref_pts[:, 0].min(), ref_pts[:, 1].min(),
                    ref_pts[:, 0].ptp(), ref_pts[:, 1].ptp())
        deco_bbox = (deco_pts[:, 0].min(), deco_pts[:, 1].min(),
                     deco_pts[:, 0].ptp(), deco_pts[:, 1].ptp())

        # Extract DECO search region (wide padding)
        deco_img, deco_cb, deco_sx, deco_sy = _extract_roi_region(
            deco_svs_path, deco_bbox, padding_factor=search_padding)
        if deco_img is None:
            return None
        deco_h, deco_w = deco_img.shape[:2]

        # Template size in DECO image space
        tpl_w_img = int(deco_bbox[2] * (1.0 + 2 * tpl_padding) * deco_sx)
        tpl_h_img = int(deco_bbox[3] * (1.0 + 2 * tpl_padding) * deco_sy)
        tpl_w_img = max(20, min(tpl_w_img, deco_w - 4))
        tpl_h_img = max(20, min(tpl_h_img, deco_h - 4))

        # Extract REF template
        ref_img, ref_cb, ref_sx, ref_sy = _extract_roi_region(
            ref_svs_path, ref_bbox, padding_factor=tpl_padding)
        if ref_img is None:
            return None
        ref_img = cv2.resize(ref_img, (tpl_w_img, tpl_h_img),
                             interpolation=cv2.INTER_LANCZOS4)
        ref_sx_adj = tpl_w_img / ref_cb[2]
        ref_sy_adj = tpl_h_img / ref_cb[3]

        # Convert to grayscale
        def _to_gray(img):
            if len(img.shape) == 2:
                return img
            if img.shape[2] == 4:
                return cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2GRAY)
            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        ref_gray = _to_gray(ref_img).astype(np.float32)
        deco_gray = _to_gray(deco_img).astype(np.float32)

        # Compute Sobel gradient magnitude — stain-invariant
        def _sobel_mag(gray):
            blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
            sx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
            sy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(sx ** 2 + sy ** 2)
            # Normalize to 0-255 for template matching
            mag_max = mag.max()
            if mag_max > 0:
                mag = (mag / mag_max * 255).astype(np.uint8)
            else:
                mag = mag.astype(np.uint8)
            # CLAHE to enhance structure contrast
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
            return clahe.apply(mag)

        ref_sobel = _sobel_mag(ref_gray)
        deco_sobel = _sobel_mag(deco_gray)

        # Apply ROI polygon mask to REF template
        ref_mask = _polygon_mask_for_crop(
            ref_coords_fullres, ref_cb, ref_sx_adj, ref_sy_adj,
            ref_sobel.shape, dilation_px=10)

        # Template matching on Sobel gradient images
        if ref_mask is not None:
            result = cv2.matchTemplate(
                deco_sobel, ref_sobel, cv2.TM_CCORR_NORMED,
                mask=ref_mask)
        else:
            result = cv2.matchTemplate(
                deco_sobel, ref_sobel, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        # Save debug images
        if debug_dir:
            try:
                os.makedirs(debug_dir, exist_ok=True)
                cv2.imwrite(os.path.join(debug_dir, "xm_sobel_ref.png"),
                            ref_sobel)
                cv2.imwrite(os.path.join(debug_dir, "xm_sobel_deco.png"),
                            deco_sobel)
                heat = cv2.normalize(result, None, 0, 255,
                                     cv2.NORM_MINMAX).astype(np.uint8)
                cv2.imwrite(os.path.join(debug_dir, "xm_sobel_heatmap.png"),
                            cv2.applyColorMap(heat, cv2.COLORMAP_JET))
            except Exception:
                pass

        if max_val < 0.06:
            return None

        # Peak isolation
        tpl_h2, tpl_w2 = ref_sobel.shape[:2]
        suppress_r = max(tpl_h2, tpl_w2)
        result_sup = result.copy()
        sy1 = max(0, max_loc[1] - suppress_r)
        sy2 = min(result.shape[0], max_loc[1] + suppress_r + 1)
        sx1 = max(0, max_loc[0] - suppress_r)
        sx2 = min(result.shape[1], max_loc[0] + suppress_r + 1)
        result_sup[sy1:sy2, sx1:sx2] = -1.0
        second_val = float(np.max(result_sup)) if result_sup.size > 0 else -1.0
        peak_isolation = (max_val - second_val) / (max_val + 1e-6)

        if peak_isolation < 0.03 and max_val < 0.40:
            return None

        ncc_scaled = float(min(1.0, max_val * 3.0))
        confidence = float(max(0.0, min(1.0,
                           0.35 * ncc_scaled + 0.65 * peak_isolation)))

        # Translation offset
        match_cx = max_loc[0] + tpl_w2 / 2.0
        match_cy = max_loc[1] + tpl_h2 / 2.0
        expected_cx = deco_w / 2.0
        expected_cy = deco_h / 2.0
        dx_full = (match_cx - expected_cx) / deco_sx if deco_sx > 0 else 0.0
        dy_full = (match_cy - expected_cy) / deco_sy if deco_sy > 0 else 0.0

        shift_mag = math.sqrt(dx_full ** 2 + dy_full ** 2)
        if shift_mag > max_shift_px:
            return None

        logger.debug(f"SobelNCC XM: peak={max_val:.3f} iso={peak_isolation:.3f} "
                     f"dx={dx_full:.1f} dy={dy_full:.1f} conf={confidence:.3f}")
        return (dx_full, dy_full, confidence)

    except Exception as e:
        logger.debug(f"SobelNCC XM failed: {e}")
        return None


def _compute_baseline_ncc(ref_svs_path, deco_svs_path,
                           ref_coords_fullres, deco_coords_fullres):
    """Compute a baseline NCC similarity at the current (unshifted) position.
    Used to decide whether refinement actually improves things.

    Uses max of intensity-NCC and Sobel-gradient-NCC for better cross-modal
    sensitivity. Raw intensity NCC is near-zero for H&E-vs-unstained, but
    Sobel gradient NCC can detect structural alignment even across stain gap.
    """
    try:
        ref_pts = np.array(ref_coords_fullres, dtype=np.float64)
        deco_pts = np.array(deco_coords_fullres, dtype=np.float64)
        ref_bbox = (ref_pts[:, 0].min(), ref_pts[:, 1].min(),
                    ref_pts[:, 0].ptp(), ref_pts[:, 1].ptp())
        deco_bbox = (deco_pts[:, 0].min(), deco_pts[:, 1].min(),
                     deco_pts[:, 0].ptp(), deco_pts[:, 1].ptp())

        ref_img, _, _, _ = _extract_roi_region(ref_svs_path, ref_bbox,
                                                padding_factor=0.05,
                                                target_max=256)
        deco_img, _, _, _ = _extract_roi_region(deco_svs_path, deco_bbox,
                                                 padding_factor=0.05,
                                                 target_max=256)
        if ref_img is None or deco_img is None:
            return 0.0

        # Resize to same dimensions
        h = min(ref_img.shape[0], deco_img.shape[0], 256)
        w = min(ref_img.shape[1], deco_img.shape[1], 256)

        def _zncc(a, b):
            a = (a - a.mean()) / (a.std() + 1e-6)
            b = (b - b.mean()) / (b.std() + 1e-6)
            return max(0.0, float(np.sum(a * b) / a.size))

        # 1. Intensity-based NCC (CLAHE normalized)
        ref_r = cv2.resize(_normalize_crossmodal(ref_img), (w, h)).astype(np.float32)
        deco_r = cv2.resize(_normalize_crossmodal(deco_img), (w, h)).astype(np.float32)
        ncc_intensity = _zncc(ref_r, deco_r)

        # 2. Sobel-gradient NCC (stain-invariant)
        def _to_gray(img):
            if len(img.shape) == 2:
                return img.astype(np.float32)
            return cv2.cvtColor(img[:, :, :3] if img.shape[2] == 4 else img,
                                cv2.COLOR_RGB2GRAY).astype(np.float32)

        def _sobel_mag(gray):
            blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
            sx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
            sy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
            return np.sqrt(sx ** 2 + sy ** 2)

        ref_sob = cv2.resize(_sobel_mag(_to_gray(ref_img)), (w, h))
        deco_sob = cv2.resize(_sobel_mag(_to_gray(deco_img)), (w, h))
        ncc_sobel = _zncc(ref_sob, deco_sob)

        # Return max of both — whichever is more informative
        return max(ncc_intensity, ncc_sobel)
    except Exception:
        return 0.0


def _cascade_refine_rois_unstained(
    ref_svs_path, deco_svs_path,
    prewarped, all_rois_full,
    output_dir=None, max_workers=4,
):
    """Run per-ROI cascade refinement (cross-modal) on VALIS-warped coordinates.

    For each ROI:
      1. Try CannyShift cross-modal
      2. Try Enhanced NCC cross-modal
      3. Validate: only keep refinement if it improves NCC vs baseline
    Returns updated prewarped dict.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Build lookup: roi_idx -> original ref coords
    roi_ref_coords = {}
    for roi in all_rois_full:
        roi_ref_coords[roi["roi_idx"]] = roi["coords"]

    refined = dict(prewarped)  # copy
    roi_indices = list(prewarped.keys())
    if not roi_indices:
        return refined

    debug_base = os.path.join(output_dir, "per_roi_refinement") if output_dir else None
    if debug_base:
        os.makedirs(debug_base, exist_ok=True)

    def _refine_one(ridx):
        """Refine a single ROI. Returns (ridx, new_coords_or_None, method, info)."""
        deco_coords = prewarped[ridx]
        ref_coords = roi_ref_coords.get(ridx)
        if ref_coords is None:
            return ridx, None, "no_ref", {}

        ref_c = np.array(ref_coords, dtype=np.float64)
        deco_c = np.array(deco_coords, dtype=np.float64)

        roi_debug = os.path.join(debug_base, f"roi_{ridx}") if debug_base else None

        # Compute baseline NCC at current position
        baseline_ncc = _compute_baseline_ncc(
            ref_svs_path, deco_svs_path, ref_c, deco_c)

        # Run cascade methods
        candidates = []

        # Method 1: Canny edge shift
        canny_result = _refine_roi_canny_shift_crossmodal(
            ref_svs_path, deco_svs_path, ref_c, deco_c,
            debug_dir=roi_debug)
        if canny_result is not None:
            candidates.append({
                "method": "canny_shift",
                "dx": canny_result[0], "dy": canny_result[1],
                "confidence": canny_result[2],
            })

        # Method 2: Enhanced NCC
        ncc_result = _refine_roi_ncc_crossmodal(
            ref_svs_path, deco_svs_path, ref_c, deco_c,
            debug_dir=roi_debug)
        if ncc_result is not None:
            candidates.append({
                "method": "enhanced_ncc",
                "dx": ncc_result[0], "dy": ncc_result[1],
                "confidence": ncc_result[2],
            })

        # Method 3: Sobel gradient NCC (stain-invariant structure matching)
        sobel_result = _refine_roi_sobel_ncc_crossmodal(
            ref_svs_path, deco_svs_path, ref_c, deco_c,
            debug_dir=roi_debug)
        if sobel_result is not None:
            candidates.append({
                "method": "sobel_ncc",
                "dx": sobel_result[0], "dy": sobel_result[1],
                "confidence": sobel_result[2],
            })

        if not candidates:
            return ridx, None, "no_candidates", {"baseline_ncc": baseline_ncc}

        # Validate each candidate: compute NCC at shifted position.
        # Cross-modal (H&E 40x → unstained 5x) NCC scores are inherently
        # low (0.04–0.15 for good matches vs 0.3+ same-stain).
        # Acceptance uses shift-proportional thresholds:
        #   - Small shifts (≤20px): NCC ≥ 0.04 suffices (minor correction)
        #   - Scales linearly to NCC ≥ 0.10 at 150px (large corrections
        #     need more evidence they're not matching noise)
        # Also requires minimum improvement over baseline to prevent
        # accepting no-op shifts where VALIS position is already optimal.
        HARD_FLOOR_NCC = 0.04
        best_cand = None
        best_val_ncc = baseline_ncc  # must beat baseline

        for cand in candidates:
            shifted = deco_c.copy()
            shifted[:, 0] += cand["dx"]
            shifted[:, 1] += cand["dy"]
            val_ncc = _compute_baseline_ncc(
                ref_svs_path, deco_svs_path, ref_c, shifted)
            cand["validation_ncc"] = val_ncc

            shift_mag = math.sqrt(cand["dx"] ** 2 + cand["dy"] ** 2)

            # Dynamic NCC minimum: scale with shift magnitude
            # Small shifts need less evidence; large shifts need more
            if shift_mag <= 20:
                dynamic_min = HARD_FLOOR_NCC
            else:
                dynamic_min = HARD_FLOOR_NCC + (shift_mag - 20) * (0.06 / 130.0)
                dynamic_min = min(dynamic_min, 0.10)

            # Minimum NCC improvement over baseline — prevents accepting
            # no-op shifts (1-2px with 0.001 improvement)
            if shift_mag <= 10:
                min_improvement = 0.003
            elif shift_mag <= 50:
                min_improvement = 0.015
            else:
                min_improvement = 0.025

            improvement = val_ncc - baseline_ncc
            if (val_ncc > best_val_ncc
                    and val_ncc >= dynamic_min
                    and improvement >= min_improvement):
                best_val_ncc = val_ncc
                best_cand = cand

        if best_cand is None:
            logger.debug(f"ROI {ridx}: no candidate beats baseline "
                         f"NCC={baseline_ncc:.3f} or below min threshold, "
                         f"keeping VALIS coords")
            return ridx, None, "baseline_better", {
                "baseline_ncc": baseline_ncc,
                "candidates": candidates,
            }

        # Apply the winning offset
        new_coords = deco_c.copy()
        new_coords[:, 0] += best_cand["dx"]
        new_coords[:, 1] += best_cand["dy"]

        logger.info(f"ROI {ridx}: refined by {best_cand['method']} "
                    f"dx={best_cand['dx']:.1f} dy={best_cand['dy']:.1f} "
                    f"baseline_ncc={baseline_ncc:.3f} → {best_val_ncc:.3f}")
        return ridx, new_coords.tolist(), best_cand["method"], {
            "baseline_ncc": baseline_ncc,
            "refined_ncc": best_val_ncc,
            "dx": best_cand["dx"], "dy": best_cand["dy"],
        }

    # Run in parallel
    results_info = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_refine_one, ridx): ridx for ridx in roi_indices}
        for fut in as_completed(futures):
            try:
                ridx, new_coords, method, info = fut.result()
                if new_coords is not None:
                    refined[ridx] = new_coords
                results_info.append({
                    "roi_idx": ridx, "method": method,
                    "accepted": new_coords is not None, **info,
                })
            except Exception as e:
                ridx = futures[fut]
                logger.warning(f"ROI {ridx} refinement exception: {e}")
                results_info.append({"roi_idx": ridx, "method": "error",
                                     "accepted": False, "error": str(e)})

    # Save refinement summary
    if debug_base:
        try:
            summary_path = os.path.join(debug_base, "refinement_summary.json")
            with open(summary_path, "w") as f:
                json.dump(results_info, f, indent=2)
        except Exception:
            pass

    accepted = sum(1 for r in results_info if r.get("accepted"))
    total = len(results_info)
    logger.info(f"Per-ROI refinement: {accepted}/{total} ROIs refined")
    return refined


# ═══════════════════════════════════════════════════════════════════════════
# Per-ROI VALIS re-registration
# ═══════════════════════════════════════════════════════════════════════════

def _valis_refine_rois_unstained(ref_svs_path, deco_svs_path,
                                  prewarped, all_rois_full,
                                  output_dir=None, valis_res=512,
                                  processing_cls=None,
                                  processing_kwargs=None,
                                  quality_gate=None,
                                  debug_subdir="per_roi_valis",
                                  step_label="Per-ROI VALIS"):
    """Re-run VALIS on each ROI crop for precise local correction.

    For each ROI:
      1. Compute a common physical extent (µm) from the DECO-warped coords
      2. Extract crops from REF and DECO covering the SAME physical area
         (critical: 40x REF vs 5x DECO have very different pixel/µm)
      3. Run VALIS rigid registration on the crop pair
      4. Extract the translation from VALIS M matrix
      5. Convert crop-pixel offset back to DECO full-res and apply

    This handles cross-modal domain gap natively since VALIS uses
    structural preprocessing (CLAHE, Luminosity) internally.

    Returns updated prewarped dict.
    """
    if not VALIS_AVAILABLE:
        logger.warning("VALIS not available — skipping per-ROI VALIS refinement")
        return prewarped

    roi_ref_coords = {}
    for roi in all_rois_full:
        roi_ref_coords[roi["roi_idx"]] = roi["coords"]

    refined = dict(prewarped)
    roi_indices = list(prewarped.keys())
    if not roi_indices:
        return refined

    # Get slide MPPs for physical-space alignment
    try:
        _ref_sl = openslide.OpenSlide(str(ref_svs_path))
        _deco_sl = openslide.OpenSlide(str(deco_svs_path))
        ref_mpp = float(_ref_sl.properties.get('openslide.mpp-x', 0.25))
        deco_mpp = float(_deco_sl.properties.get('openslide.mpp-x', 2.0))
        _ref_sl.close()
        _deco_sl.close()
    except Exception:
        ref_mpp, deco_mpp = 0.25, 2.0
    logger.info(f"  Per-ROI VALIS: REF mpp={ref_mpp:.4f}, DECO mpp={deco_mpp:.4f}")

    debug_base = os.path.join(output_dir, debug_subdir) if output_dir else None
    if debug_base:
        os.makedirs(debug_base, exist_ok=True)

    results_info = []
    total = len(roi_indices)
    logger.info(f"{step_label} refinement: processing {total} ROIs "
                f"(resolution={valis_res}px)")

    padding = 0.8  # 80% extra on each side

    for count, ridx in enumerate(roi_indices):
        deco_coords = np.array(prewarped[ridx], dtype=np.float64)
        ref_coords_raw = roi_ref_coords.get(ridx)
        if ref_coords_raw is None:
            results_info.append({"roi_idx": ridx, "accepted": False,
                                 "method": "no_ref", "dx": 0, "dy": 0})
            continue

        ref_coords = np.array(ref_coords_raw, dtype=np.float64)

        # ROI debug dir
        roi_debug = os.path.join(debug_base, f"roi_{ridx}") if debug_base else None
        if roi_debug:
            os.makedirs(roi_debug, exist_ok=True)

        try:
            # ── Physical-scale-matched crop extraction ──────────────
            # Both crops must cover the SAME physical area (µm) and be
            # resized to the SAME pixel dimensions so tissue appears at
            # identical scale.  40x REF (~0.25 µm/px) and 5x DECO
            # (~2.0 µm/px) have ~8× pixel-density difference.
            #
            # Strategy: compute a common physical extent in µm, then
            # extract each crop from its slide (at whatever level is
            # efficient), and RESIZE both to a common (valis_res × valis_res)
            # output so VALIS sees same-scale tissue.

            # Use DECO warped coords to define the physical region
            deco_w_px = deco_coords[:, 0].max() - deco_coords[:, 0].min()
            deco_h_px = deco_coords[:, 1].max() - deco_coords[:, 1].min()
            roi_w_um = deco_w_px * deco_mpp
            roi_h_um = deco_h_px * deco_mpp

            # Physical extent with padding (minimum 200 µm)
            extent_w_um = max(roi_w_um * (1 + 2 * padding), 200.0)
            extent_h_um = max(roi_h_um * (1 + 2 * padding), 200.0)

            # Target output size — maintain aspect ratio, fit in valis_res
            aspect = extent_w_um / extent_h_um if extent_h_um > 0 else 1.0
            if aspect >= 1.0:
                out_w = valis_res
                out_h = max(64, int(valis_res / aspect))
            else:
                out_h = valis_res
                out_w = max(64, int(valis_res * aspect))

            # ── Extract DECO crop ──
            deco_cx, deco_cy = deco_coords.mean(axis=0)
            deco_extent_w = extent_w_um / deco_mpp   # full-res px
            deco_extent_h = extent_h_um / deco_mpp
            deco_x0 = int(max(0, deco_cx - deco_extent_w / 2))
            deco_y0 = int(max(0, deco_cy - deco_extent_h / 2))
            deco_rw = int(deco_extent_w)
            deco_rh = int(deco_extent_h)

            # ── Extract REF crop ──
            ref_cx, ref_cy = ref_coords.mean(axis=0)
            ref_extent_w = extent_w_um / ref_mpp     # full-res px
            ref_extent_h = extent_h_um / ref_mpp
            ref_x0 = int(max(0, ref_cx - ref_extent_w / 2))
            ref_y0 = int(max(0, ref_cy - ref_extent_h / 2))
            ref_rw = int(ref_extent_w)
            ref_rh = int(ref_extent_h)

            # Read from slides using best available level, then resize
            def _read_and_resize(svs_path, x0, y0, rw, rh, target_w, target_h):
                """Read a region from slide and resize to exact target dims."""
                sl = openslide.OpenSlide(str(svs_path))
                sw, sh = sl.dimensions
                # Clamp to slide bounds
                rw = min(rw, sw - x0)
                rh = min(rh, sh - y0)
                if rw < 10 or rh < 10:
                    sl.close()
                    return None
                # Pick best level for efficient reading
                ds_needed = max(1, max(rw, rh) // 2048)
                level = 0
                for lv in range(sl.level_count):
                    if sl.level_downsamples[lv] <= ds_needed:
                        level = lv
                    else:
                        break
                lv_ds = sl.level_downsamples[level]
                read_w = int(rw / lv_ds)
                read_h = int(rh / lv_ds)
                if read_w < 4 or read_h < 4:
                    sl.close()
                    return None
                region = sl.read_region((x0, y0), level, (read_w, read_h))
                sl.close()
                img = np.array(region.convert("RGB"))
                # Resize to exact target dimensions — this ensures both
                # crops are at the same physical scale in pixels
                img = cv2.resize(img, (target_w, target_h),
                                 interpolation=cv2.INTER_AREA)
                return img

            ref_img = _read_and_resize(
                ref_svs_path, ref_x0, ref_y0, ref_rw, ref_rh, out_w, out_h)
            deco_img = _read_and_resize(
                deco_svs_path, deco_x0, deco_y0, deco_rw, deco_rh, out_w, out_h)

            if ref_img is None or deco_img is None:
                results_info.append({"roi_idx": ridx, "accepted": False,
                                     "method": "crop_failed", "dx": 0, "dy": 0})
                continue

            # Scale factors: output pixels per full-res DECO pixel
            # (needed later to convert VALIS crop-space shift back to full-res)
            deco_sx = out_w / deco_rw if deco_rw > 0 else 1.0
            deco_sy = out_h / deco_rh if deco_rh > 0 else 1.0

            # Set up VALIS temp dir for this ROI
            roi_valis_dir = Path(roi_debug) / "valis_temp" if roi_debug else Path(
                tempfile.mkdtemp(prefix=f"roi_valis_{ridx}_"))
            roi_valis_dir.mkdir(parents=True, exist_ok=True)
            roi_results_dir = (Path(roi_debug) / "valis_results" if roi_debug
                               else roi_valis_dir.parent / f"roi_valis_results_{ridx}")

            # Write crops
            cv2.imwrite(str(roi_valis_dir / "01_ref.png"),
                        cv2.cvtColor(ref_img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(roi_valis_dir / "02_deco.png"),
                        cv2.cvtColor(deco_img, cv2.COLOR_RGB2BGR))

            # Run VALIS — rigid only (no non-rigid at ROI level)
            if roi_results_dir.exists():
                shutil.rmtree(roi_results_dir)

            registrar = registration.Valis(
                str(roi_valis_dir), str(roi_results_dir),
                max_image_dim_px=valis_res,
                max_processed_image_dim_px=valis_res,
                max_non_rigid_registration_dim_px=0,  # rigid only
                create_masks=True, imgs_ordered=True,
                reference_img_f="01_ref.png",
                align_to_reference=True,
            )

            _pp_cls = processing_cls or CLAHEGrayProcessor
            _pp_kwargs = processing_kwargs or {"clip_limit": 3.0, "tile_size": 8}
            try:
                registrar.register(
                    brightfield_processing_cls=_pp_cls,
                    brightfield_processing_kwargs=_pp_kwargs,
                )
            except Exception as reg_err:
                logger.debug(f"ROI {ridx} VALIS register raised: {reg_err}")

            # Extract M matrix from DECO slide
            slide_list = list(registrar.slide_dict.values())
            if len(slide_list) < 2:
                del registrar, slide_list
                results_info.append({"roi_idx": ridx, "accepted": False,
                                     "method": "valis_failed", "dx": 0, "dy": 0})
                # Cleanup
                try:
                    shutil.rmtree(roi_results_dir, ignore_errors=True)
                    if not roi_debug:
                        shutil.rmtree(roi_valis_dir, ignore_errors=True)
                except Exception:
                    pass
                continue

            deco_slide_v = slide_list[1]

            # The M matrix maps DECO crop → REF crop space (rigid affine)
            M = deco_slide_v.M
            # Free registrar immediately to avoid OOM with many ROIs
            M_copy = M.copy() if M is not None else None
            del registrar, deco_slide_v, slide_list
            _cleanup_gpu_memory()

            if M_copy is None:
                results_info.append({"roi_idx": ridx, "accepted": False,
                                     "method": "no_M_matrix", "dx": 0, "dy": 0})
                try:
                    shutil.rmtree(roi_results_dir, ignore_errors=True)
                    if not roi_debug:
                        shutil.rmtree(roi_valis_dir, ignore_errors=True)
                except Exception:
                    pass
                continue
            M = M_copy

            # Extract translation from M (in crop-pixel space)
            # M is 3x3 homography; for rigid, [0,2] and [1,2] are translation
            tx_crop = M[0, 2]  # pixels in crop space
            ty_crop = M[1, 2]

            # Convert crop-pixel shift to full-res shift
            # deco_sx = crop_pixels / fullres_pixels, so
            # fullres_shift = crop_shift / deco_sx
            dx_fullres = tx_crop / deco_sx if deco_sx > 0 else 0
            dy_fullres = ty_crop / deco_sy if deco_sy > 0 else 0

            shift_mag = math.sqrt(dx_fullres ** 2 + dy_fullres ** 2)

            # Save debug overlay
            if roi_debug:
                try:
                    deco_tinted = _gray_to_green(deco_img)
                    M_2x3 = M[:2, :].astype(np.float64)
                    h_r, w_r = ref_img.shape[:2]
                    warped = cv2.warpAffine(
                        deco_tinted, M_2x3, (w_r, h_r),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(255, 255, 255))
                    blend = cv2.addWeighted(ref_img, 0.5, warped, 0.5, 0)
                    cv2.imwrite(str(Path(roi_debug) / "valis_blend.png"),
                                cv2.cvtColor(blend, cv2.COLOR_RGB2BGR))
                    # Also save ref and deco crops
                    cv2.imwrite(str(Path(roi_debug) / "ref_crop.png"),
                                cv2.cvtColor(ref_img, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(Path(roi_debug) / "deco_crop.png"),
                                cv2.cvtColor(deco_img, cv2.COLOR_RGB2BGR))
                except Exception:
                    pass

            # Quality gate: reject if shift/rotation/scale exceed limits
            _gate = quality_gate or {}
            _max_shift = _gate.get("max_shift_px", 500)
            _max_rot = _gate.get("max_rotation_deg", 5.0)
            _max_scale = _gate.get("max_scale_deviation", 0.15)
            _min_shift = _gate.get("min_shift_px", 1.0)

            rotation_deg = abs(math.degrees(math.atan2(M[1, 0], M[0, 0])))
            scale_x = math.sqrt(M[0, 0] ** 2 + M[1, 0] ** 2)
            scale_deviation = abs(scale_x - 1.0)

            accepted = True
            reject_reason = ""
            if shift_mag > _max_shift:
                accepted = False
                reject_reason = f"shift {shift_mag:.0f}px > {_max_shift:.0f}px limit"
            elif rotation_deg > _max_rot:
                accepted = False
                reject_reason = f"rotation {rotation_deg:.1f}° > {_max_rot:.1f}° limit"
            elif scale_deviation > _max_scale:
                accepted = False
                reject_reason = f"scale deviation {scale_deviation:.3f} > {_max_scale}"
            elif shift_mag < _min_shift:
                accepted = False
                reject_reason = f"shift {shift_mag:.1f}px < {_min_shift}px (no correction needed)"

            if accepted:
                new_coords = deco_coords.copy()
                new_coords[:, 0] += dx_fullres
                new_coords[:, 1] += dy_fullres
                refined[ridx] = new_coords.tolist()
                logger.info(f"ROI {ridx}: {step_label} refined "
                            f"dx={dx_fullres:.1f} dy={dy_fullres:.1f} "
                            f"({shift_mag:.0f}px) rot={rotation_deg:.2f}°")
            else:
                logger.debug(f"ROI {ridx}: {step_label} rejected — {reject_reason}")

            results_info.append({
                "roi_idx": ridx, "accepted": accepted,
                "method": debug_subdir,
                "dx": round(dx_fullres, 1), "dy": round(dy_fullres, 1),
                "shift_mag": round(shift_mag, 1),
                "rotation_deg": round(rotation_deg, 2),
                "scale_x": round(scale_x, 4),
                "reject_reason": reject_reason if not accepted else "",
            })

            # Cleanup heavy VALIS dirs
            try:
                shutil.rmtree(roi_results_dir, ignore_errors=True)
                # Keep valis_temp in debug mode (has the input crops)
                if not roi_debug:
                    shutil.rmtree(roi_valis_dir, ignore_errors=True)
            except Exception:
                pass

            # Periodic memory cleanup
            if (count + 1) % 10 == 0:
                _cleanup_gpu_memory()
                logger.info(f"  {step_label}: {count + 1}/{total} done")

        except Exception as e:
            logger.warning(f"ROI {ridx} {step_label} refinement exception: {e}")
            results_info.append({"roi_idx": ridx, "accepted": False,
                                 "method": "error", "dx": 0, "dy": 0,
                                 "error": str(e)[:200]})

    # Save summary
    if debug_base:
        try:
            summary_path = os.path.join(debug_base, f"{debug_subdir}_summary.json")
            with open(summary_path, "w") as f:
                json.dump(results_info, f, indent=2)
        except Exception:
            pass

    accepted_count = sum(1 for r in results_info if r.get("accepted"))
    logger.info(f"{step_label} refinement: {accepted_count}/{total} ROIs refined")
    _cleanup_gpu_memory()
    return refined


def _select_best_warps(all_rois_full, transform_entries):
    """For each ROI, pick the warp from the tissue whose REF bbox center is
    closest to the ROI centroid. Prevents stale overwrites when multiple
    tissues claim the same ROI."""
    roi_centroid = {}
    for roi in all_rois_full:
        roi_centroid[roi["roi_idx"]] = roi["centroid"]

    candidates: Dict[int, List] = {}
    for t in transform_entries:
        bx, by, bw, bh = t["ref_bbox_fullres"]
        tcx, tcy = bx + bw / 2, by + bh / 2
        for wr in t.get("warped_rois", []):
            ridx = wr["roi_idx"]
            candidates.setdefault(ridx, []).append(
                (wr["deco_coords_fullres"], tcx, tcy, t["tissue_idx"]))

    prewarped = {}
    for ridx, cands in candidates.items():
        if len(cands) == 1:
            prewarped[ridx] = cands[0][0]
            continue
        rc = roi_centroid.get(ridx)
        if rc is None:
            prewarped[ridx] = cands[0][0]
            continue
        cx, cy = rc
        best_coords, best_d = cands[0][0], float("inf")
        for coords, tcx, tcy, tidx in cands:
            d = math.sqrt((cx - tcx) ** 2 + (cy - tcy) ** 2)
            if d < best_d:
                best_d, best_coords = d, coords
        prewarped[ridx] = best_coords
    return prewarped


def _canny_dilate_per_roi_from_crops(
        prewarped, all_rois_full, transform_entries,
        output_dir=None, valis_res=512, processing_name="CannyDilate"):
    """Per-ROI refinement using existing tissue-level crops.

    For each ROI, sub-crops a patch from the tissue ref_crop.png and
    deco_crop.png around the ROI centroid.  Small ROIs are zoomed out
    (minimum patch 384px) so there is enough structural context.

    processing_name: which preprocessor to use. One of:
      "CannyDilate", "DeDoDe", "SmoothedGrad", "Luminosity", "CLAHEGray"
    """
    if not VALIS_AVAILABLE:
        logger.warning("VALIS not available -- skipping per-ROI CannyDilate")
        return prewarped

    from valis import registration, feature_matcher
    from valis.preprocessing import Luminosity

    # Map name → (class, kwargs)
    _PP_MAP = {
        "CannyDilate": (CannyDilateProcessor,
                        {"low_thresh": 30, "high_thresh": 100, "dilate_size": 11}),
        "SmoothedGrad": (SmoothedGradientProcessor, {"blur_ksize": 3}),
        "CLAHEGray": (CLAHEGrayProcessor, {"clip_limit": 3.0, "tile_size": 8}),
        "Luminosity": (Luminosity, {}),
    }

    # DeDoDe needs special VALIS kwargs (neural matcher)
    _dedode_extra_valis = None
    if processing_name == "DeDoDe":
        try:
            _cleanup_gpu_memory()
            dd = DeDoDeFD(num_features=7500)
            _dedode_extra_valis = {
                "matcher": feature_matcher.LightGlueMatcher(dd),
                "max_image_dim_px": min(valis_res, 1024),
                "create_masks": True,
            }
            pp_cls, pp_kwargs = Luminosity, {}
        except Exception as e:
            logger.warning(f"DeDoDe init failed ({e}), falling back to CannyDilate")
            processing_name = "CannyDilate"
            pp_cls, pp_kwargs = _PP_MAP["CannyDilate"]
    else:
        pp_cls, pp_kwargs = _PP_MAP.get(processing_name, _PP_MAP["CannyDilate"])

    logger.info(f"Per-ROI refinement preprocessor: {processing_name}")

    debug_base = os.path.join(output_dir, "per_roi_canny_dilate") if output_dir else None
    if debug_base:
        os.makedirs(debug_base, exist_ok=True)

    roi_tissue_map = {}
    for te in transform_entries:
        for wr in te.get("warped_rois", []):
            roi_tissue_map[wr["roi_idx"]] = te

    roi_ref_coords = {}
    for roi in all_rois_full:
        roi_ref_coords[roi["roi_idx"]] = roi["coords"]

    tissue_crop_cache = {}
    results_info = []
    refined = dict(prewarped)
    total = len(prewarped)
    count = 0
    MIN_PATCH_PX = 384

    for ridx in sorted(prewarped.keys()):
        count += 1
        te = roi_tissue_map.get(ridx)
        if te is None:
            results_info.append({"roi_idx": ridx, "accepted": False,
                                 "method": "no_tissue", "dx": 0, "dy": 0})
            continue

        tissue_idx = te["tissue_idx"]

        if tissue_idx not in tissue_crop_cache:
            tissue_dir = os.path.join(output_dir, f"tissue_{tissue_idx}")
            rp = os.path.join(tissue_dir, "ref_crop.png")
            dp = os.path.join(tissue_dir, "deco_crop.png")
            if os.path.exists(rp) and os.path.exists(dp):
                r = cv2.imread(rp)
                d = cv2.imread(dp)
                if r is not None and d is not None:
                    tissue_crop_cache[tissue_idx] = (
                        cv2.cvtColor(r, cv2.COLOR_BGR2RGB),
                        cv2.cvtColor(d, cv2.COLOR_BGR2RGB))
                else:
                    tissue_crop_cache[tissue_idx] = None
            else:
                tissue_crop_cache[tissue_idx] = None

        cached = tissue_crop_cache.get(tissue_idx)
        if cached is None:
            results_info.append({"roi_idx": ridx, "accepted": False,
                                 "method": "no_crops", "dx": 0, "dy": 0})
            continue

        ref_full, deco_full = cached
        crop_h, crop_w = ref_full.shape[:2]
        deco_h, deco_w = deco_full.shape[:2]

        ref_coords_raw = roi_ref_coords.get(ridx)
        if ref_coords_raw is None:
            results_info.append({"roi_idx": ridx, "accepted": False,
                                 "method": "no_ref_coords", "dx": 0, "dy": 0})
            continue

        try:
            ref_coords = np.array(ref_coords_raw, dtype=np.float64)
            ref_bbox = te.get("ref_bbox_fullres", [0, 0, crop_w, crop_h])
            ref_origin_x, ref_origin_y = ref_bbox[0], ref_bbox[1]
            ref_full_w, ref_full_h = ref_bbox[2], ref_bbox[3]

            sx = crop_w / max(ref_full_w, 1)
            sy = crop_h / max(ref_full_h, 1)

            roi_cx = (ref_coords[:, 0].mean() - ref_origin_x) * sx
            roi_cy = (ref_coords[:, 1].mean() - ref_origin_y) * sy
            roi_w = (ref_coords[:, 0].max() - ref_coords[:, 0].min()) * sx
            roi_h = (ref_coords[:, 1].max() - ref_coords[:, 1].min()) * sy

            patch_w = max(MIN_PATCH_PX, int(roi_w * 2.5))
            patch_h = max(MIN_PATCH_PX, int(roi_h * 2.5))
            usable_w = min(crop_w, deco_w)
            usable_h = min(crop_h, deco_h)
            patch_w = min(patch_w, usable_w)
            patch_h = min(patch_h, usable_h)

            px0 = max(0, int(roi_cx - patch_w // 2))
            py0 = max(0, int(roi_cy - patch_h // 2))
            px1 = min(usable_w, px0 + patch_w)
            py1 = min(usable_h, py0 + patch_h)
            if (px1 - px0) < patch_w:
                px0 = max(0, px1 - patch_w)
            if (py1 - py0) < patch_h:
                py0 = max(0, py1 - patch_h)

            actual_w = px1 - px0
            actual_h = py1 - py0
            if actual_w < 64 or actual_h < 64:
                results_info.append({"roi_idx": ridx, "accepted": False,
                                     "method": "patch_too_small", "dx": 0, "dy": 0})
                continue

            ref_patch = ref_full[py0:py1, px0:px1].copy()
            deco_patch = deco_full[py0:py1, px0:px1].copy()

            ph, pw = ref_patch.shape[:2]
            if max(pw, ph) > valis_res:
                scale_down = valis_res / max(pw, ph)
                new_w = max(64, int(pw * scale_down))
                new_h = max(64, int(ph * scale_down))
                ref_patch = cv2.resize(ref_patch, (new_w, new_h), interpolation=cv2.INTER_AREA)
                deco_patch = cv2.resize(deco_patch, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                scale_down = 1.0

            roi_debug = os.path.join(debug_base, f"roi_{ridx}") if debug_base else None
            roi_valis_dir = tempfile.mkdtemp(prefix=f"cd_roi{ridx}_")
            img_dir = os.path.join(roi_valis_dir, "images")
            os.makedirs(img_dir, exist_ok=True)
            cv2.imwrite(os.path.join(img_dir, "01_ref.png"),
                        cv2.cvtColor(ref_patch, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(img_dir, "02_deco.png"),
                        cv2.cvtColor(deco_patch, cv2.COLOR_RGB2BGR))
            if roi_debug:
                os.makedirs(roi_debug, exist_ok=True)
                cv2.imwrite(os.path.join(roi_debug, "ref_patch.png"),
                            cv2.cvtColor(ref_patch, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(roi_debug, "deco_patch.png"),
                            cv2.cvtColor(deco_patch, cv2.COLOR_RGB2BGR))

            roi_results_dir = roi_valis_dir + "_results"
            # Non-rigid for DeDoDe, rigid-only for others
            nr_dim = valis_res if processing_name == "DeDoDe" else 0
            valis_kw = dict(
                max_image_dim_px=valis_res, max_processed_image_dim_px=valis_res,
                max_non_rigid_registration_dim_px=nr_dim,
                create_masks=True, imgs_ordered=True,
                reference_img_f="01_ref.png", align_to_reference=True)
            if _dedode_extra_valis:
                valis_kw.update(_dedode_extra_valis)
            registrar = registration.Valis(img_dir, roi_results_dir, **valis_kw)
            try:
                registrar.register(
                    brightfield_processing_cls=pp_cls,
                    brightfield_processing_kwargs=pp_kwargs)
            except Exception as reg_err:
                logger.debug(f"ROI {ridx} {processing_name} register: {reg_err}")

            slide_list = list(registrar.slide_dict.values())
            if len(slide_list) < 2:
                del registrar, slide_list
                results_info.append({"roi_idx": ridx, "accepted": False,
                                     "method": "valis_failed", "dx": 0, "dy": 0})
                shutil.rmtree(roi_results_dir, ignore_errors=True)
                shutil.rmtree(roi_valis_dir, ignore_errors=True)
                continue

            ref_slide_v = slide_list[0]
            deco_slide_v = slide_list[1]
            M = deco_slide_v.M
            use_nr = nr_dim > 0

            if M is None:
                del registrar, slide_list
                results_info.append({"roi_idx": ridx, "accepted": False,
                                     "method": "no_M", "dx": 0, "dy": 0})
                shutil.rmtree(roi_results_dir, ignore_errors=True)
                shutil.rmtree(roi_valis_dir, ignore_errors=True)
                continue

            # Get ROI polygon in patch-pixel coords
            roi_pts_crop = ref_coords.copy()
            roi_pts_crop[:, 0] = (roi_pts_crop[:, 0] - ref_origin_x) * sx - px0
            roi_pts_crop[:, 1] = (roi_pts_crop[:, 1] - ref_origin_y) * sy - py0
            # Scale to VALIS processing resolution
            roi_pts_valis = roi_pts_crop * scale_down

            if use_nr:
                # Non-rigid: warp each point through the deformation field
                try:
                    warped_pts = deco_slide_v.warp_xy_from_to(
                        roi_pts_valis, ref_slide_v, non_rigid=True)
                    # Shift = warped - original in VALIS space
                    shifts_valis = warped_pts - roi_pts_valis
                    # Convert back to fullres
                    shifts_crop = shifts_valis / scale_down
                    shifts_fullres_x = shifts_crop[:, 0] / sx
                    shifts_fullres_y = shifts_crop[:, 1] / sy
                    dx_fullres = float(np.median(shifts_fullres_x))
                    dy_fullres = float(np.median(shifts_fullres_y))
                    shift_mag = math.sqrt(dx_fullres ** 2 + dy_fullres ** 2)
                    # For non-rigid, apply per-point warping
                    deco_coords = np.array(prewarped[ridx], dtype=np.float64)
                    new_coords = deco_coords.copy()
                    new_coords[:, 0] += shifts_fullres_x
                    new_coords[:, 1] += shifts_fullres_y
                except Exception as nr_err:
                    logger.debug(f"ROI {ridx} non-rigid warp failed: {nr_err}, "
                                 f"falling back to rigid M")
                    use_nr = False

            if not use_nr:
                # Rigid: simple translation from M
                M_copy = M.copy()
                tx_crop = M_copy[0, 2] / scale_down if scale_down > 0 else 0
                ty_crop = M_copy[1, 2] / scale_down if scale_down > 0 else 0
                dx_fullres = tx_crop / sx
                dy_fullres = ty_crop / sy
                shift_mag = math.sqrt(dx_fullres ** 2 + dy_fullres ** 2)
                deco_coords = np.array(prewarped[ridx], dtype=np.float64)
                new_coords = deco_coords.copy()
                new_coords[:, 0] += dx_fullres
                new_coords[:, 1] += dy_fullres

            del registrar, ref_slide_v, deco_slide_v, slide_list

            rotation_deg = abs(math.degrees(math.atan2(M[1, 0], M[0, 0])))
            scale_x_val = math.sqrt(M[0, 0] ** 2 + M[1, 0] ** 2)
            scale_dev = abs(scale_x_val - 1.0)

            accepted = True
            reject_reason = ""
            if shift_mag > 500:
                accepted, reject_reason = False, f"shift {shift_mag:.0f}px > 500px"
            elif rotation_deg > 5.0 and not use_nr:
                accepted, reject_reason = False, f"rotation {rotation_deg:.1f} > 5 deg"
            elif scale_dev > 0.15 and not use_nr:
                accepted, reject_reason = False, f"scale {scale_dev:.3f} > 0.15"
            elif shift_mag < 0.3:
                accepted, reject_reason = False, f"shift {shift_mag:.1f}px < 0.3px"

            if accepted:
                refined[ridx] = new_coords.tolist()
                logger.info(f"ROI {ridx}: {processing_name} refined "
                            f"dx={dx_fullres:.1f} dy={dy_fullres:.1f} "
                            f"({shift_mag:.0f}px) patch={actual_w}x{actual_h}"
                            f"{' [non-rigid]' if use_nr else ''}")
            else:
                logger.debug(f"ROI {ridx}: {processing_name} rejected -- {reject_reason}")

            if roi_debug:
                try:
                    M_2x3 = M[:2, :].astype(np.float64)
                    warped = cv2.warpAffine(deco_patch, M_2x3,
                        (ref_patch.shape[1], ref_patch.shape[0]),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
                    blend = cv2.addWeighted(ref_patch, 0.5, warped, 0.5, 0)
                    cv2.imwrite(os.path.join(roi_debug, "canny_blend.png"),
                                cv2.cvtColor(blend, cv2.COLOR_RGB2BGR))
                except Exception:
                    pass

            results_info.append({
                "roi_idx": ridx, "accepted": accepted,
                "method": "per_roi_canny_dilate", "tissue_idx": tissue_idx,
                "patch_size": f"{actual_w}x{actual_h}",
                "dx": round(dx_fullres, 1), "dy": round(dy_fullres, 1),
                "shift_mag": round(shift_mag, 1),
                "rotation_deg": round(rotation_deg, 2),
                "reject_reason": reject_reason if not accepted else ""})

            shutil.rmtree(roi_results_dir, ignore_errors=True)
            if not roi_debug:
                shutil.rmtree(roi_valis_dir, ignore_errors=True)

            if count % 10 == 0:
                _cleanup_gpu_memory()
                logger.info(f"  Per-ROI CannyDilate: {count}/{total} done")

        except Exception as e:
            logger.warning(f"ROI {ridx} {processing_name} exception:{e}")
            results_info.append({"roi_idx": ridx, "accepted": False,
                                 "method": "error", "dx": 0, "dy": 0,
                                 "error": str(e)[:200]})

    tissue_crop_cache.clear()
    if debug_base:
        try:
            with open(os.path.join(debug_base, "canny_dilate_summary.json"), "w") as f:
                json.dump(results_info, f, indent=2)
        except Exception:
            pass

    accepted_count = sum(1 for r in results_info if r.get("accepted"))
    logger.info(f"Per-ROI CannyDilate: {accepted_count}/{total} ROIs refined")
    _cleanup_gpu_memory()
    return refined


def _build_aligned_geojson(all_rois_full, transform_entries,
                           deco_dims, deco_mpp,
                           ref_svs_path=None, deco_svs_path=None,
                           output_dir=None, settings=None):
    """Build GeoJSON with ROIs transformed to DECO space."""
    if settings is None:
        settings = {}
    logger.info(f"_build_aligned_geojson settings: per_roi_refine={settings.get('unstained_per_roi_refinement')}, "
                f"per_roi_valis={settings.get('unstained_per_roi_valis')}, "
                f"per_roi_canny_dilate={settings.get('unstained_per_roi_canny_dilate')}")
    prewarped = _select_best_warps(all_rois_full, transform_entries)

    # ── Optional per-ROI cascade refinement (cross-modal, NCC-based) ──
    if settings.get("unstained_per_roi_refinement", False):
        if ref_svs_path and deco_svs_path:
            logger.info("Running per-ROI cascade refinement (cross-modal)...")
            prewarped = _cascade_refine_rois_unstained(
                str(ref_svs_path), str(deco_svs_path),
                prewarped, all_rois_full,
                output_dir=output_dir,
                max_workers=4,
            )
            logger.info("Per-ROI cascade refinement complete")
        else:
            logger.warning("Per-ROI refinement enabled but slide paths not provided")

    # ── Optional per-ROI VALIS re-registration ──
    if settings.get("unstained_per_roi_valis", False):
        if ref_svs_path and deco_svs_path:
            valis_res = settings.get("valis_processing_resolution", 512)
            # Cap per-ROI VALIS resolution (higher is slower, 512 is usually enough)
            valis_res = min(valis_res, 768)
            logger.info("Running per-ROI VALIS re-registration...")
            prewarped = _valis_refine_rois_unstained(
                str(ref_svs_path), str(deco_svs_path),
                prewarped, all_rois_full,
                output_dir=output_dir,
                valis_res=valis_res,
            )
            logger.info("Per-ROI VALIS refinement complete")
        else:
            logger.warning("Per-ROI VALIS enabled but slide paths not provided")

    h_tissues = [t for t in transform_entries if t.get("H_ref_to_deco") is not None]
    filtered = _filter_h_tissues(h_tissues) if len(h_tissues) >= 3 else h_tissues
    global_H = (_compute_global_fallback_H(filtered)
                if filtered else np.eye(3))

    features_out = []
    for roi in all_rois_full:
        ridx = roi["roi_idx"]
        label = roi.get("label", "FREEHAND")
        coords_list = roi["coords"].tolist()

        if ridx in prewarped:
            deco_coords = prewarped[ridx]
        else:
            tissue = _find_tissue_for_roi(coords_list, filtered)
            if tissue is not None:
                H = np.array(tissue["H_ref_to_deco"])
            else:
                H = global_H
            deco_coords = _transform_roi_with_H(coords_list, H)

        ring = [[c[0], c[1]] for c in deco_coords]
        if ring and ring[0] != ring[-1]:
            ring.append(ring[0])

        features_out.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {
                "roi_id": f"AID:{ridx}",
                "label": label,
            },
        })

    geojson = {
        "type": "FeatureCollection",
        "features": features_out,
        "properties": {
            "image": {
                "Width": str(deco_dims[0]),
                "Height": str(deco_dims[1]),
                "MicronPerPixels": str(deco_mpp),
                "annotation_mpp": str(deco_mpp),
            }
        },
    }
    return geojson


# ═══════════════════════════════════════════════════════════════════════════
# Check image generation (compatible with existing results viewer)
# ═══════════════════════════════════════════════════════════════════════════

def _draw_roi_overlay(thumb_bgr, roi_coords_list, full_dims, thumb_dims,
                      fill_alpha=0.25, line_width=0):
    """Draw ROI polygons on a slide thumbnail with green filled mask.
    roi_coords_list is a list of Nx2 coordinate arrays in full-res pixel space.
    line_width=0 means fill only (no border)."""
    overlay = thumb_bgr.copy()
    sx = thumb_dims[0] / full_dims[0]
    sy = thumb_dims[1] / full_dims[1]

    all_pts = []
    for coords in roi_coords_list:
        pts = np.array(coords, dtype=np.float32)
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        all_pts.append(pts.astype(np.int32))

    if all_pts:
        mask = np.zeros(overlay.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, all_pts, 255)
        green = np.zeros_like(overlay)
        green[:, :] = (0, 255, 0)
        roi_fill = cv2.bitwise_and(green, green, mask=mask)
        cv2.addWeighted(roi_fill, fill_alpha, overlay, 1.0, 0, overlay)

    if line_width > 0:
        for pts in all_pts:
            cv2.polylines(overlay, [pts], True, (0, 200, 0), line_width, cv2.LINE_AA)

    return overlay


def _generate_check_images(ref_svs, deco_svs, all_rois_full,
                           transform_entries, output_dir, check_h=2500,
                           check_level=None, check_level_ref=None,
                           check_level_deco=None, slide_id=None):
    """Generate check_ref.png, check_deco.png, check_overlay.png.
    check_level: used for both if check_level_ref/check_level_deco not set.
    check_level_deco=1 gives deco at level 1 (hi-res); ref can stay at level 2.
    """
    output_dir = Path(output_dir)
    lvl_r = check_level_ref if check_level_ref is not None else check_level
    lvl_d = check_level_deco if check_level_deco is not None else check_level

    if lvl_r is not None or lvl_d is not None:
        slide_r = openslide.OpenSlide(str(ref_svs))
        ref_full = slide_r.dimensions
        lr = min(lvl_r or 2, slide_r.level_count - 1)
        target_h_r = int(ref_full[1] / slide_r.level_downsamples[lr])
        slide_r.close()
        ref_thumb, _, ref_full = _get_thumbnail(str(ref_svs), target_h_r)

        slide_d = openslide.OpenSlide(str(deco_svs))
        deco_full = slide_d.dimensions
        ld = min(lvl_d or 2, slide_d.level_count - 1)
        target_h_d = int(deco_full[1] / slide_d.level_downsamples[ld])
        slide_d.close()
        deco_thumb, _, deco_full = _get_thumbnail(str(deco_svs), target_h_d)
    else:
        ref_thumb, _, ref_full = _get_thumbnail(str(ref_svs), check_h)
        deco_thumb, _, deco_full = _get_thumbnail(str(deco_svs), check_h)
    ref_tdims = (ref_thumb.shape[1], ref_thumb.shape[0])
    deco_tdims = (deco_thumb.shape[1], deco_thumb.shape[0])

    ref_coords = [r["coords"].tolist() for r in all_rois_full]
    ref_overlay = _draw_roi_overlay(ref_thumb, ref_coords, ref_full, ref_tdims)

    prewarped = _select_best_warps(all_rois_full, transform_entries)
    h_tissues = [t for t in transform_entries if t.get("H_ref_to_deco") is not None]
    filtered = _filter_h_tissues(h_tissues) if len(h_tissues) >= 3 else h_tissues
    global_H = _compute_global_fallback_H(filtered) if filtered else np.eye(3)

    deco_coords_list = []
    for roi in all_rois_full:
        ridx = roi["roi_idx"]
        if ridx in prewarped:
            deco_coords_list.append(prewarped[ridx])
        else:
            tissue = _find_tissue_for_roi(roi["coords"].tolist(), filtered)
            H = np.array(tissue["H_ref_to_deco"]) if tissue else global_H
            deco_coords_list.append(
                _transform_roi_with_H(roi["coords"].tolist(), H))

    deco_overlay = _draw_roi_overlay(deco_thumb, deco_coords_list,
                                     deco_full, deco_tdims)

    th = min(ref_overlay.shape[0], deco_overlay.shape[0])
    rs = th / ref_overlay.shape[0]
    ds = th / deco_overlay.shape[0]
    ref_r = cv2.resize(ref_overlay, None, fx=rs, fy=rs)
    deco_r = cv2.resize(deco_overlay, None, fx=ds, fy=ds)

    bar_w = 10
    bar = np.full((th, bar_w, 3), 200, dtype=np.uint8)
    sbs = np.hstack([ref_r, bar, deco_r])

    ref_path = str(output_dir / _fname("check_ref.png", slide_id))
    deco_path = str(output_dir / _fname("check_deco.png", slide_id))
    sbs_path = str(output_dir / _fname("check_overlay.png", slide_id))

    cv2.imwrite(ref_path, cv2.cvtColor(ref_overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(deco_path, cv2.cvtColor(deco_overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(sbs_path, cv2.cvtColor(sbs, cv2.COLOR_RGB2BGR))

    logger.info(f"  Check images saved ({sbs.shape[1]}x{sbs.shape[0]})")
    return sbs_path, ref_path, deco_path


# ═══════════════════════════════════════════════════════════════════════════
# Run manifest generation
# ═══════════════════════════════════════════════════════════════════════════

def _generate_manifest(output_dir, ref_svs_path, target_svs_path,
                       annotation_path, n_features, elapsed,
                       geojson_filename, slide_id=None,
                       roi_crops=None):
    manifest = {
        "run_id": os.path.basename(output_dir),
        "slide_id": slide_id or os.path.basename(output_dir),
        "ref_svs_filename": Path(ref_svs_path).name,
        "target_svs_filename": Path(target_svs_path).name,
        "annotation_filename": Path(annotation_path).name,
        "num_features": n_features,
        "processing_time_sec": round(elapsed, 2),
        "check_files": {
            "sbs": _fname("check_overlay.png", slide_id),
            "ref": _fname("check_ref.png", slide_id),
            "deco": _fname("check_deco.png", slide_id),
        },
        "aligned_geojson": geojson_filename,
        "pipeline": "unstained_per_tissue_valis",
        "roi_crops": roi_crops or [],
    }
    manifest_path = os.path.join(
        output_dir, _fname("run_manifest.json", slide_id))
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def run_unstained_pipeline(
    ref_svs_path: str,
    annotation_path: str,
    target_svs_path: str,
    output_dir: str,
    progress_callback: Optional[Callable] = None,
    **settings,
) -> Dict[str, Any]:
    """Run the per-tissue VALIS alignment pipeline for stained-to-unstained.

    Parameters match the existing run_alignment_pipeline() interface so the
    router can call either one interchangeably.

    Returns a result dict compatible with execute_pipeline() in pipeline.py:
        success, message, check_image_path, aligned_geojson_path,
        metrics, processing_time_sec
    """
    t0 = time.perf_counter()
    slide_id: Optional[str] = settings.get("slide_id")

    def report(stage, pct, msg):
        logger.info(f"  [{stage}] {pct}% — {msg}")
        if progress_callback:
            try:
                progress_callback(stage, pct, msg)
            except Exception:
                pass

    _log_memory("pipeline start")
    os.makedirs(output_dir, exist_ok=True)
    ref_svs = Path(ref_svs_path)
    deco_svs = Path(target_svs_path)
    ann_path = Path(annotation_path) if annotation_path else None

    if not ref_svs.exists():
        return {"success": False, "message": f"REF SVS not found: {ref_svs}",
                "processing_time_sec": 0}
    if not deco_svs.exists():
        return {"success": False, "message": f"DECO SVS not found: {deco_svs}",
                "processing_time_sec": 0}
    if ann_path and not ann_path.exists():
        return {"success": False,
                "message": f"Annotation file not found: {ann_path}",
                "processing_time_sec": 0}

    try:
        # ── Load thumbnails ──────────────────────────────────────────
        report("Thumbnails", 5, "Loading slide thumbnails...")
        ref_thumb, ref_scale, ref_full_dims = _get_thumbnail(str(ref_svs))
        deco_thumb, deco_scale, deco_full_dims = _get_thumbnail(str(deco_svs))
        ref_tdims = (ref_thumb.shape[1], ref_thumb.shape[0])
        deco_tdims = (deco_thumb.shape[1], deco_thumb.shape[0])

        # ── Detect REF tissues ───────────────────────────────────────
        report("Detection", 10, "Detecting REF tissues...")
        ref_mask, ref_regions = _detect_tissues_ref(ref_thumb)
        cv2.imwrite(os.path.join(output_dir, _fname("ref_tissue_mask.png", slide_id)), ref_mask)
        logger.info(f"    Found {len(ref_regions)} raw REF tissues")

        # ── Zone optimization ─────────────────────────────────────────
        report("Detection", 12, "Optimizing registration zones...")
        ref_regions = _optimize_registration_zones(
            ref_regions, ref_mask, ref_scale, ref_thumb)
        logger.info(f"    After zone optimization: {len(ref_regions)} zones")

        # ── Parse and filter by ROIs ─────────────────────────────────
        ann_type = "JSON" if ann_path and _is_json_annotation(ann_path) else "XML"
        report("Detection", 15, f"Parsing {ann_type} annotations...")
        all_rois_full = []
        if ann_path and ann_path.exists():
            roi_centroids = _parse_roi_centroids(ann_path, ref_scale)
            logger.info(f"    {len(roi_centroids)} ROI centroids from {ann_type}")
            ref_regions_filtered = _filter_ref_by_rois(ref_regions, roi_centroids)
            logger.info(f"    Kept {len(ref_regions_filtered)}/{len(ref_regions)} "
                        f"REF tissues with ROIs")
            all_rois_full = _parse_rois_full(ann_path)
            logger.info(f"    {len(all_rois_full)} full ROIs parsed")

            # ── Rescue orphaned ROIs ──────────────────────────────────
            # If any ROIs don't fall inside a detected tissue, create
            # synthetic tissue regions around them so they still get
            # aligned instead of being silently dropped.
            synthetic = _create_synthetic_tissues_from_orphan_rois(
                all_rois_full, ref_regions_filtered, ref_scale, ref_thumb,
                ref_mask=ref_mask)
            if synthetic:
                logger.info(f"    Created {len(synthetic)} synthetic tissue(s) "
                            f"for orphaned ROIs")
                ref_regions_filtered.extend(synthetic)
        else:
            ref_regions_filtered = ref_regions

        ref_sorted = sorted(ref_regions_filtered, key=lambda r: r.area,
                            reverse=True)
        if not ref_sorted:
            return {"success": False,
                    "message": "No REF tissues with ROIs found",
                    "processing_time_sec": time.perf_counter() - t0}

        # ── Global VALIS alignment (full thumbnails, then cropped pass 2) ──
        report("Alignment", 18, "Running global VALIS alignment...")
        global_valis_result = _run_global_valis_alignment_with_refinement(
            ref_thumb, deco_thumb, output_dir,
            ref_scale, deco_scale,
            ref_sorted, all_rois_full,
            bf_cls=settings.get("brightfield_processing_cls"),
            bf_kwargs=settings.get("brightfield_processing_kwargs"))
        anchor_H = global_valis_result.get("anchor_H")
        # Clean up heavy global VALIS temp files (keep overlaps + processed for debug)
        try:
            for gp in [Path(output_dir) / "global_valis_pass1",
                        Path(output_dir) / "global_valis_pass2"]:
                for vt in gp.glob("**/valis_temp"):
                    for heavy in ("deformation_fields", "masks",
                                  "rigid_registration", "non_rigid_registration"):
                        hd = vt / heavy
                        if hd.is_dir():
                            shutil.rmtree(hd, ignore_errors=True)
        except Exception:
            pass
        _cleanup_gpu_memory()
        _log_memory("after global VALIS")

        if anchor_H is None:
            logger.warning("  Global VALIS failed — falling back to "
                           "scale-based mapping")
        else:
            logger.info(f"  Using {global_valis_result.get('selected_pass', 'pass1')} "
                        "global anchor for tissue matching")

        # ── Match all REF tissues to DECO using global H ─────────────
        report("Alignment", 22, "Mapping REF tissues to DECO...")
        all_matches = _detect_deco_guided_by_ref(
            ref_sorted, ref_tdims, deco_thumb, deco_tdims,
            anchor_H=anchor_H, ref_scale=ref_scale,
            deco_scale=deco_scale, global_pass_result=global_valis_result.get("pass2")
            if global_valis_result.get("selected_pass") == "pass2"
            else global_valis_result.get("pass1"),
            aggressive=True)

        results = []
        transform_entries = []
        pair_idx = 0
        tissue_indices_filter = settings.get("tissue_indices")

        roi_assignment = _preassign_rois_to_tissues(
            all_rois_full, all_matches, ref_scale)

        for i, (ref_r, deco_r, score, det) in enumerate(all_matches):
            if tissue_indices_filter is not None and pair_idx not in tissue_indices_filter:
                logger.info(f"  Skipping tissue {pair_idx} (not in filter {tissue_indices_filter})")
                pair_idx += 1
                continue
            pct = 25 + int(55 * (i + 1) / max(len(all_matches), 1))
            tissue_rois = roi_assignment.get(pair_idx, [])
            report("Alignment", pct,
                   f"Aligning tissue {pair_idx} ({len(tissue_rois)} ROIs)...")
            vr, te = _align_one_pair(
                ref_svs, deco_svs, output_dir, ref_r, deco_r, score,
                pair_idx, ref_scale, deco_scale, anchor_H=anchor_H,
                global_pass_result=(global_valis_result.get("pass2")
                                    if global_valis_result.get("selected_pass") == "pass2"
                                    else global_valis_result.get("pass1")),
                tissue_rois=tissue_rois,
                brightfield_processing_cls=settings.get("brightfield_processing_cls"),
                brightfield_processing_kwargs=settings.get("brightfield_processing_kwargs"),
                preprocessor_candidates=settings.get("preprocessor_candidates"),
                preferred_preprocessor=settings.get("preprocessor_priority", "") or settings.get("unstained_preprocessor_priority", ""),
                valis_processing_resolution=int(settings.get("valis_processing_resolution", 2048)))
            te["tissue_idx"] = pair_idx
            results.append(vr)
            transform_entries.append(te)
            pair_idx += 1

            # ── Aggressive cleanup between tissues to prevent OOM ──
            # 1. Delete heavy VALIS temp files from the tissue we just finished
            #    (deformation fields, masks, processed images — keep overlaps for debug)
            try:
                td = Path(output_dir) / f"tissue_{te['tissue_idx']}"
                for trial_or_vt in list(td.glob("_trial_*/valis_temp")) + list(td.glob("valis_temp")):
                    for heavy in ("deformation_fields", "masks",
                                  "rigid_registration", "non_rigid_registration"):
                        hd = trial_or_vt / heavy
                        if hd.is_dir():
                            shutil.rmtree(hd, ignore_errors=True)
                    # Keep "processed" and "overlaps" dirs for debugging
            except Exception:
                pass

            # 2. Free Python memory and return heap to OS
            _cleanup_gpu_memory()
            _log_memory(f"after tissue {te['tissue_idx']}")

        # ── Save tissue match visualization ──────────────────────────
        deco_regions = [m[1] for m in all_matches]
        _create_match_visualization(
            ref_thumb, deco_thumb, ref_regions, deco_regions,
            all_matches, Path(output_dir) / _fname("tissue_matches.png", slide_id))

        # ── Save per-tissue transforms ───────────────────────────────
        transforms_path = Path(output_dir) / _fname("valis_transforms.json", slide_id)
        with open(transforms_path, "w") as f:
            json.dump({"tissues": transform_entries}, f, indent=2)

        # ── Generate aligned GeoJSON ─────────────────────────────────
        report("GeoJSON", 85, "Generating aligned GeoJSON...")
        deco_mpp = 2.0
        try:
            s = openslide.OpenSlide(str(deco_svs))
            deco_mpp = float(s.properties.get("openslide.mpp-x", 2.0))
            s.close()
        except Exception:
            pass

        geojson = _build_aligned_geojson(
            all_rois_full, transform_entries, deco_full_dims, deco_mpp,
            ref_svs_path=str(ref_svs), deco_svs_path=str(deco_svs),
            output_dir=output_dir, settings=settings)

        base_stem = Path(annotation_path).stem
        if slide_id:
            geojson_filename = f"{slide_id}_{base_stem}_aligned.geojson"
        else:
            geojson_filename = f"{base_stem}_aligned.geojson"
        geojson_path = os.path.join(output_dir, geojson_filename)
        with open(geojson_path, "w", encoding="utf-8") as f:
            json.dump(geojson, f, indent=2)
        logger.info(f"  Aligned GeoJSON saved: {geojson_path}")

        # ── Generate check images ────────────────────────────────────
        report("Check Image", 90, "Generating check images...")
        check_level = settings.get("check_level", 3)
        sbs_path, ref_check, deco_check = _generate_check_images(
            ref_svs, deco_svs, all_rois_full, transform_entries,
            output_dir, check_level=check_level,
            check_level_ref=settings.get("check_level_ref"),
            check_level_deco=settings.get("check_level_deco"),
            slide_id=slide_id)

        # ── Extract per-ROI crops ───────────────────────────────────
        report("ROI Crops", 92, f"Extracting per-ROI crops for {len(all_rois_full)} ROIs...")
        roi_manifest = []
        try:
            # ROI crop extraction is modern-ui-only debug output; skip in Q-sgh-api.
            raise ImportError("ROI crop extraction not available in Q-sgh-api")

            roi_crops_dir = os.path.join(output_dir, "roi_crops")
            os.makedirs(roi_crops_dir, exist_ok=True)

            # Build a lookup from the aligned geojson for target coords
            aligned_features = geojson.get("features", [])

            ref_slide = openslide.OpenSlide(str(ref_svs))
            deco_slide = openslide.OpenSlide(str(deco_svs))
            ref_mpp = float(ref_slide.properties.get("openslide.mpp-x", 0.25))

            try:
                for i, roi in enumerate(all_rois_full):
                    roi_label = roi.get("label", "") or f"ROI_{i}"
                    safe_label = "".join(
                        c if c.isalnum() or c in "._-" else "_" for c in roi_label)
                    roi_dir = os.path.join(roi_crops_dir, f"roi_{i:03d}_{safe_label}")
                    os.makedirs(roi_dir, exist_ok=True)

                    # Reference coords and bbox
                    ref_coords = roi["coords"].tolist() if hasattr(roi["coords"], "tolist") else roi["coords"]
                    pts = np.array(ref_coords, dtype=np.float32)
                    bx, by, bw, bh = cv2.boundingRect(pts.astype(np.int32))
                    ref_bbox = (bx, by, bw, bh)
                    area_px = abs(cv2.contourArea(pts))
                    area_um2 = area_px * (ref_mpp ** 2)

                    # Target (aligned) coords from aligned geojson
                    if i < len(aligned_features):
                        afeat = aligned_features[i]
                        target_ring = afeat["geometry"]["coordinates"][0]
                        target_coords = [c[:2] for c in target_ring]
                        # Remove closing point if duplicated
                        if len(target_coords) > 1 and target_coords[0] == target_coords[-1]:
                            target_coords = target_coords[:-1]
                    else:
                        target_coords = ref_coords

                    tgt_pts = np.array(target_coords, dtype=np.float32)
                    tx, ty, tw, th = cv2.boundingRect(tgt_pts.astype(np.int32))
                    target_bbox = (tx, ty, tw, th)

                    # Adaptive crop size based on ROI dimensions
                    roi_max_dim = max(bw, bh) if bw > 0 and bh > 0 else 1024
                    crop_size = min(4096, max(256, int(roi_max_dim * 1.5)))

                    # Reference crop
                    ref_crop_path = os.path.join(roi_dir, "reference.png")
                    _crop_roi_from_slide(
                        ref_slide, ref_coords, ref_bbox,
                        ref_crop_path, crop_size,
                        roi_label=roi_label, is_reference=True)

                    # Target crop
                    target_crop_path = os.path.join(roi_dir, "target.png")
                    _crop_roi_from_slide(
                        deco_slide, target_coords, target_bbox,
                        target_crop_path, crop_size,
                        roi_label=roi_label, is_reference=False)

                    roi_manifest.append({
                        "index": i,
                        "roi_id": f"AID:{roi.get('roi_idx', i)}",
                        "label": roi_label,
                        "bbox_ref": list(ref_bbox),
                        "bbox_target": list(target_bbox),
                        "area_um2": round(area_um2, 2),
                        "num_vertices": len(ref_coords),
                        "has_holes": False,
                        "ref_image": f"roi_crops/roi_{i:03d}_{safe_label}/reference.png",
                        "target_image": f"roi_crops/roi_{i:03d}_{safe_label}/target.png",
                    })
                report("ROI Crops", 94, f"Extracted {len(roi_manifest)} ROI crop pairs")
            finally:
                ref_slide.close()
                deco_slide.close()
        except Exception as e:
            report("ROI Crops", 94, f"ROI crop extraction failed: {e}")
            logger.error(f"ROI crop extraction failed: {e}", exc_info=True)

        # ── Generate manifest ────────────────────────────────────────
        report("Manifest", 95, "Writing run manifest...")
        elapsed = time.perf_counter() - t0
        _generate_manifest(
            output_dir, ref_svs_path, target_svs_path, annotation_path,
            len(all_rois_full), elapsed, geojson_filename,
            slide_id=slide_id, roi_crops=roi_manifest)

        # ── Build result dict ────────────────────────────────────────
        n_matched = len(all_matches)
        avg_score = (sum(m[2] for m in all_matches) / n_matched
                     if n_matched else 0)
        n_warped = sum(len(te.get("warped_rois", []))
                       for te in transform_entries)

        result = {
            "success": True,
            "message": (f"Per-tissue VALIS alignment completed: "
                        f"{n_matched} tissues matched, "
                        f"{n_warped}/{len(all_rois_full)} ROIs warped"),
            "check_image_path": sbs_path,
            "check_ref_path": ref_check,
            "check_deco_path": deco_check,
            "aligned_geojson_path": geojson_path,
            "metrics": {
                "global_alignment": {
                    "inlier_ratio": round(avg_score, 4),
                    "inliers": n_matched,
                },
                "tissues_matched": n_matched,
                "tissues_total": len(ref_regions),
                "rois_warped": n_warped,
                "rois_total": len(all_rois_full),
                "per_tissue": [
                    {
                        "tissue_idx": r.get("ref_tissue_id"),
                        "method": r.get("method"),
                        "h_error_px": r.get("h_verification_error_px"),
                        "chosen_preprocessor": r.get("chosen_preprocessor"),
                    }
                    for r in results if r.get("success")
                ],
            },
            "processing_time_sec": round(elapsed, 2),
        }

        report("Complete", 100,
               f"Done in {elapsed:.1f}s — {n_matched} tissues, "
               f"{n_warped} ROIs warped")
        return result

    except Exception as e:
        logger.error(f"Unstained pipeline failed: {e}", exc_info=True)
        return {
            "success": False,
            "message": f"Pipeline error: {e}",
            "processing_time_sec": round(time.perf_counter() - t0, 2),
        }
    finally:
        # Aggressive cleanup to free all large objects before next run
        # Clear any VALIS temp dirs left in tissue folders to reclaim disk
        try:
            od = Path(output_dir)
            for tissue_d in sorted(od.glob("tissue_*")):
                for vt in tissue_d.glob("**/valis_temp"):
                    # Keep overlaps + processed dirs for debugging
                    for subdir_name in ("deformation_fields", "masks",
                                         "rigid_registration",
                                         "non_rigid_registration"):
                        sd = vt / subdir_name
                        if sd.is_dir():
                            shutil.rmtree(sd, ignore_errors=True)
        except Exception:
            pass
        # Also clean up global VALIS pass temp files
        try:
            od = Path(output_dir)
            for gp in [od / "global_valis_pass1", od / "global_valis_pass2"]:
                for vt in gp.glob("**/valis_temp"):
                    for heavy in ("deformation_fields", "masks",
                                  "rigid_registration", "non_rigid_registration"):
                        hd = vt / heavy
                        if hd.is_dir():
                            shutil.rmtree(hd, ignore_errors=True)
        except Exception:
            pass
        _cleanup_gpu_memory()
        _log_memory("pipeline finished")
        logger.info("run_unstained_pipeline: final memory cleanup done")


# ═══════════════════════════════════════════════════════════════════════════
# Per-ROI best-preprocessor merging
# ═══════════════════════════════════════════════════════════════════════════

def _score_roi_at_location(ref_img, deco_img, cx, cy, patch_radius=48):
    """NCC between preprocessed ref and warped deco at (cx, cy).

    ref_img and deco_img are the VALIS-processed images from the
    non_rigid_registration folder — both grayscale, same coordinate frame.
    Higher NCC = better local alignment.
    """
    h, w = ref_img.shape[:2]
    r = patch_radius
    y1, y2 = max(0, cy - r), min(h, cy + r)
    x1, x2 = max(0, cx - r), min(w, cx + r)
    if y2 - y1 < 8 or x2 - x1 < 8:
        return 0.0

    ref_p = ref_img[y1:y2, x1:x2].astype(np.float32)
    deco_p = deco_img[y1:y2, x1:x2].astype(np.float32)

    # Use gradient magnitude so the comparison is intensity-independent
    ref_gx = cv2.Sobel(ref_p, cv2.CV_32F, 1, 0, ksize=3)
    ref_gy = cv2.Sobel(ref_p, cv2.CV_32F, 0, 1, ksize=3)
    deco_gx = cv2.Sobel(deco_p, cv2.CV_32F, 1, 0, ksize=3)
    deco_gy = cv2.Sobel(deco_p, cv2.CV_32F, 0, 1, ksize=3)
    ref_grad = np.sqrt(ref_gx ** 2 + ref_gy ** 2)
    deco_grad = np.sqrt(deco_gx ** 2 + deco_gy ** 2)

    rn = ref_grad - ref_grad.mean()
    dn = deco_grad - deco_grad.mean()
    denom = np.sqrt(np.sum(rn ** 2) * np.sum(dn ** 2))
    if denom < 1e-10:
        return 0.0
    return float(np.sum(rn * dn) / denom)


def merge_best_per_roi(
    ref_svs_path: str,
    deco_svs_path: str,
    annotation_path: str,
    preprocessor_runs: List[Dict],
    output_dir: str,
    check_level_ref: int = None,
    check_level_deco: int = None,
    patch_radius: int = 48,
    slide_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Merge results from N preprocessor pipeline runs by picking the best
    alignment per ROI.

    preprocessor_runs: list of ``{"name": str, "output_dir": str}``.
    Each output_dir must contain ``valis_transforms.json`` and per-tissue
    VALIS registration output with the ``non_rigid_registration/`` images.

    For every ROI, the function loads the VALIS-warped preprocessed images
    from each run, computes gradient-NCC at the ROI location, and keeps the
    coordinates from the preprocessor with the highest score.

    Returns a result dict with the merged GeoJSON path, check image path,
    and a per-ROI summary.
    """
    t0 = time.perf_counter()
    os.makedirs(output_dir, exist_ok=True)

    all_rois = _parse_rois_full(Path(annotation_path))
    logger.info(f"  merge_best_per_roi: {len(all_rois)} ROIs, "
                f"{len(preprocessor_runs)} preprocessors")

    # ── Load transforms from each preprocessor run ────────────────────
    pp_data: Dict[str, dict] = {}
    for run in preprocessor_runs:
        tf_path = Path(run["output_dir"]) / _fname("valis_transforms.json", slide_id)
        if not tf_path.exists():
            tf_path = Path(run["output_dir"]) / "valis_transforms.json"
        if not tf_path.exists():
            logger.warning(f"  Missing transforms: {tf_path}")
            continue
        with open(tf_path, "r") as f:
            pp_data[run["name"]] = json.load(f)

    if not pp_data:
        return {"success": False, "message": "No valid preprocessor results found"}

    # ── Index warped ROI coords:  pp_warps[roi_idx][pp_name] ──────────
    pp_warps: Dict[int, Dict[str, dict]] = {}
    for pp_name, data in pp_data.items():
        for tissue in data.get("tissues", []):
            tidx = tissue["tissue_idx"]
            for wr in tissue.get("warped_rois", []):
                ridx = wr["roi_idx"]
                if ridx not in pp_warps:
                    pp_warps[ridx] = {}
                pp_warps[ridx][pp_name] = {
                    "coords": wr["deco_coords_fullres"],
                    "tissue_idx": tidx,
                }

    # ── Group ROIs by tissue ──────────────────────────────────────────
    tissue_rois: Dict[int, List[int]] = {}
    for ridx, pp_map in pp_warps.items():
        tidx = next(iter(pp_map.values()))["tissue_idx"]
        tissue_rois.setdefault(tidx, []).append(ridx)

    # ── Compute global H early for tie-breaking ─────────────────────
    first_pp_name = next(iter(pp_data))
    _h_tissues = [t for t in pp_data[first_pp_name].get("tissues", [])
                  if t.get("H_ref_to_deco")]
    _h_filtered = (_filter_h_tissues(_h_tissues) if len(_h_tissues) >= 3
                   else _h_tissues)
    global_H = (_compute_global_fallback_H(_h_filtered)
                if _h_filtered else np.eye(3))

    # ── Score each preprocessor at each ROI ───────────────────────────
    best_per_roi: Dict[int, dict] = {}

    for tidx, roi_indices in tissue_rois.items():
        pp_imgs: Dict[str, tuple] = {}
        for run in preprocessor_runs:
            pp_name = run["name"]
            tissue_dir = (Path(run["output_dir"]) / f"tissue_{tidx}"
                          / "valis_results" / "valis_temp")
            ref_path = deco_path = None
            for subdir in ["non_rigid_registration", "rigid_registration"]:
                rp = tissue_dir / subdir / "0_01_ref.png"
                dp = tissue_dir / subdir / "1_02_deco.png"
                if rp.exists() and dp.exists():
                    ref_path, deco_path = rp, dp
                    break

            if ref_path is not None:
                pp_imgs[pp_name] = (
                    cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE),
                    cv2.imread(str(deco_path), cv2.IMREAD_GRAYSCALE),
                )
            else:
                logger.warning(f"  Missing registration images: "
                               f"{pp_name} tissue {tidx}")

        if not pp_imgs:
            for ridx in roi_indices:
                if ridx not in pp_warps:
                    continue
                candidates = pp_warps[ridx]
                if len(candidates) <= 1:
                    only_pp = next(iter(candidates))
                    best_per_roi[ridx] = {
                        "coords": candidates[only_pp]["coords"],
                        "preprocessor": only_pp, "score": 0.0,
                    }
                else:
                    roi = next((r for r in all_rois if r["roi_idx"] == ridx), None)
                    if roi is None:
                        only_pp = next(iter(candidates))
                        best_per_roi[ridx] = {
                            "coords": candidates[only_pp]["coords"],
                            "preprocessor": only_pp, "score": 0.0,
                        }
                        continue
                    h_ref = _transform_roi_with_H(roi["coords"].tolist(), global_H)
                    h_cx = np.mean([p[0] for p in h_ref])
                    h_cy = np.mean([p[1] for p in h_ref])
                    best_pp, best_d, best_coords = None, float("inf"), None
                    for pp_name, info in candidates.items():
                        c = np.array(info["coords"])
                        cx, cy = c.mean(axis=0)
                        d = math.sqrt((cx - h_cx)**2 + (cy - h_cy)**2)
                        if d < best_d:
                            best_d, best_pp, best_coords = d, pp_name, info["coords"]
                    logger.info(f"    ROI {ridx}: no scoring images, "
                                f"picked {best_pp} (closest to global H, "
                                f"gap={best_d:.0f}px)")
                    best_per_roi[ridx] = {
                        "coords": best_coords,
                        "preprocessor": best_pp, "score": 0.0,
                    }
            continue

        # Get ref_bbox_fullres from first available preprocessor
        first_pp = next(iter(pp_data))
        tissue_meta = None
        for t in pp_data[first_pp].get("tissues", []):
            if t["tissue_idx"] == tidx:
                tissue_meta = t
                break
        if tissue_meta is None:
            continue
        ox, oy, ow, oh = tissue_meta["ref_bbox_fullres"]

        for ridx in roi_indices:
            roi = next((r for r in all_rois if r["roi_idx"] == ridx), None)
            if roi is None:
                continue
            cx_f, cy_f = roi["centroid"]

            best_score, best_pp, best_coords = -2.0, None, None
            scores_log = []

            for pp_name, (ref_nr, deco_nr) in pp_imgs.items():
                if pp_name not in pp_warps.get(ridx, {}):
                    continue
                img_h, img_w = ref_nr.shape[:2]
                px = int((cx_f - ox) / ow * img_w)
                py = int((cy_f - oy) / oh * img_h)

                sc = _score_roi_at_location(
                    ref_nr, deco_nr, px, py, patch_radius)
                scores_log.append(f"{pp_name}={sc:.4f}")
                if sc > best_score:
                    best_score = sc
                    best_pp = pp_name
                    best_coords = pp_warps[ridx][pp_name]["coords"]

            if best_coords is not None:
                best_per_roi[ridx] = {
                    "coords": best_coords,
                    "preprocessor": best_pp,
                    "score": best_score,
                }
                logger.info(f"    ROI {ridx}: {' | '.join(scores_log)} "
                            f"→ {best_pp}")

    # ── Fallback for ROIs not warped by any preprocessor ──────────────
    for roi in all_rois:
        ridx = roi["roi_idx"]
        if ridx in best_per_roi:
            continue
        tissue = _find_tissue_for_roi(roi["coords"].tolist(), _h_filtered)
        H = np.array(tissue["H_ref_to_deco"]) if tissue else global_H
        best_per_roi[ridx] = {
            "coords": _transform_roi_with_H(roi["coords"].tolist(), H),
            "preprocessor": "H_fallback",
            "score": 0.0,
        }

    # ── Build merged GeoJSON ──────────────────────────────────────────
    deco_mpp = 2.0
    deco_full = (10000, 10000)
    try:
        s = openslide.OpenSlide(str(deco_svs_path))
        deco_mpp = float(s.properties.get("openslide.mpp-x", 2.0))
        deco_full = s.dimensions
        s.close()
    except Exception:
        pass

    features = []
    for roi in all_rois:
        ridx = roi["roi_idx"]
        info = best_per_roi.get(ridx)
        if info is None:
            continue
        ring = [[c[0], c[1]] for c in info["coords"]]
        if ring and ring[0] != ring[-1]:
            ring.append(ring[0])
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {
                "roi_id": f"AID:{ridx}",
                "label": roi.get("label", "FREEHAND"),
                "preprocessor": info["preprocessor"],
                "alignment_score": round(info["score"], 4),
            },
        })

    geojson = {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "image": {
                "Width": str(deco_full[0]),
                "Height": str(deco_full[1]),
                "MicronPerPixels": str(deco_mpp),
                "annotation_mpp": str(deco_mpp),
            }
        },
    }
    base_stem = Path(annotation_path).stem
    if slide_id:
        geojson_filename = f"{slide_id}_{base_stem}_merged.geojson"
    else:
        geojson_filename = f"{base_stem}_merged.geojson"
    geojson_path = os.path.join(output_dir, geojson_filename)
    with open(geojson_path, "w", encoding="utf-8") as f:
        json.dump(geojson, f, indent=2)
    logger.info(f"  Merged GeoJSON → {geojson_path}")

    # ── Build merged transform entries for check images ───────────────
    merged_transforms = []
    for t in pp_data[first_pp].get("tissues", []):
        mt = dict(t)
        mt["warped_rois"] = [
            {"roi_idx": ridx, "deco_coords_fullres": best_per_roi[ridx]["coords"]}
            for ridx in (wr["roi_idx"] for wr in t.get("warped_rois", []))
            if ridx in best_per_roi
        ]
        merged_transforms.append(mt)

    sbs_path, ref_check, deco_check = _generate_check_images(
        Path(ref_svs_path), Path(deco_svs_path),
        all_rois, merged_transforms, output_dir,
        check_level_ref=check_level_ref,
        check_level_deco=check_level_deco,
        slide_id=slide_id)

    # ── Summary ───────────────────────────────────────────────────────
    pp_counts: Dict[str, int] = {}
    for info in best_per_roi.values():
        pp = info["preprocessor"]
        pp_counts[pp] = pp_counts.get(pp, 0) + 1

    summary = {
        "roi_count": len(best_per_roi),
        "per_preprocessor_count": pp_counts,
        "per_roi": {
            str(ridx): {
                "preprocessor": info["preprocessor"],
                "score": round(info["score"], 4),
            }
            for ridx, info in best_per_roi.items()
        },
    }
    summary_path = os.path.join(output_dir, _fname("merge_summary.json", slide_id))
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.perf_counter() - t0
    logger.info(f"  Merge complete in {elapsed:.1f}s: "
                f"{pp_counts}")

    return {
        "success": True,
        "message": (f"Merged {len(best_per_roi)} ROIs from "
                    f"{len(preprocessor_runs)} preprocessors"),
        "geojson_path": geojson_path,
        "check_image_path": sbs_path,
        "summary": summary,
        "processing_time_sec": round(elapsed, 2),
    }
