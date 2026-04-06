################################################################
#################### image_matching (2.1.2) ####################
################################################################

"""Tissue mask extraction for SVS slides using SafeOtsu."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
from loguru import logger

import slideflow as sf
from slideflow.slide import qc as sfqc


DEFAULT_TILE_PX = 299
DEFAULT_TILE_UM = 302


def _configure_slideflow_environment() -> None:
    """Configure optional Slideflow/VIPS environment hints.

    Uses environment variables if already set; only fills missing values.
    """

    os.environ.setdefault("SF_SLIDE_BACKEND", "libvips")
    os.environ.setdefault("VIPS_CONCURRENCY", "4")
    os.environ.setdefault("VIPS_WARNING", "1")


def _pick_level_by_max_w_h(
    level_dims: Iterable[Tuple[int, int]], target_max_w_h: int
) -> int:
    """Pick the lowest-res level with height <= target_max_w_h.

    Falls back to the smallest level if none match.
    """

    dims = list(level_dims)
    candidates = [i for i, (w, h) in enumerate(dims) if max(w, h) >= target_max_w_h]
    logger.debug("Level dimensions: {}", dims)
    logger.debug("Candidate levels for max_w_h {}: {}", target_max_w_h, candidates)
    return candidates[-1] if candidates else (len(dims) - 1)


class SafeOtsu(sfqc.Otsu):
    """Otsu tissue detector with safer thumbnail rendering via libvips."""

    def __init__(self, slide_level: int | None = None, max_thumb_px: int = 4096):
        super().__init__(slide_level=slide_level)
        self.slide_level = slide_level
        self.max_thumb_px = int(max_thumb_px)

    def _thumb_from_slide(self, wsi: sf.WSI):
        dims = wsi.slide.level_dimensions
        level = self.slide_level

        if level is None:
            candidates = [i for i, (w, h) in enumerate(dims) if max(w, h) <= self.max_thumb_px]
            level = candidates[-1] if candidates else (len(dims) - 1)

        for lv in range(level, -1, -1):
            try:
                vi = wsi.slide.read_level(level=lv, to_numpy=False)

                if getattr(vi, "bands", 3) == 4:
                    vi = vi.extract_band(0, n=3)
                if getattr(vi, "format", None) != "uchar":
                    vi = vi.cast("uchar")

                max_side = max(vi.width, vi.height)
                if max_side > self.max_thumb_px:
                    vi = vi.resize(self.max_thumb_px / max_side, kernel="nearest")

                mem = vi.write_to_memory()
                return np.frombuffer(mem, dtype=np.uint8).reshape(vi.height, vi.width, vi.bands)

            except Exception:
                continue

        raise RuntimeError("SafeOtsu: failed to render any pyramid level via libvips.")


def _bounds_to_level_mask(
    *,
    bounds_l0: Tuple[int, int, int, int],
    base_dims: Tuple[int, int],
    level_dims: Tuple[int, int],
) -> np.ndarray:
    """Create a boolean mask (True=exclude) from level-0 bounds.

    Slideflow's Otsu applies ``~mask`` internally; in practice this means:
    - mask True  => excluded/ignored
    - mask False => included/used
    """

    x0, y0, x1, y1 = map(int, bounds_l0)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid bounds (must satisfy x1>x0 and y1>y0): {bounds_l0}")

    base_w, base_h = base_dims
    if base_w <= 0 or base_h <= 0:
        raise ValueError(f"Invalid base dimensions: {base_dims}")

    level_w, level_h = level_dims
    if level_w <= 0 or level_h <= 0:
        raise ValueError(f"Invalid level dimensions: {level_dims}")

    # Clip bounds to the slide at level 0.
    x0 = max(0, min(x0, base_w))
    x1 = max(0, min(x1, base_w))
    y0 = max(0, min(y0, base_h))
    y1 = max(0, min(y1, base_h))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Bounds clip to empty region at level 0: {(x0, y0, x1, y1)}")

    sx = level_w / float(base_w)
    sy = level_h / float(base_h)

    x0_l = int(round(x0 * sx))
    x1_l = int(round(x1 * sx))
    y0_l = int(round(y0 * sy))
    y1_l = int(round(y1 * sy))

    x0_l = max(0, min(x0_l, level_w))
    x1_l = max(0, min(x1_l, level_w))
    y0_l = max(0, min(y0_l, level_h))
    y1_l = max(0, min(y1_l, level_h))
    if x1_l <= x0_l or y1_l <= y0_l:
        raise ValueError(f"Bounds clip to empty region at level: {(x0_l, y0_l, x1_l, y1_l)}")

    mask = np.ones((level_h, level_w), dtype=bool)
    mask[y0_l:y1_l, x0_l:x1_l] = False
    return mask


def _qc_accepts_mask_arg(qc_method) -> bool:
    """Return True if qc_method appears to accept a `mask=` kwarg."""

    try:
        sig = inspect.signature(qc_method)
    except (TypeError, ValueError):
        try:
            sig = inspect.signature(qc_method.__call__)
        except (TypeError, ValueError, AttributeError):
            return False

    params = sig.parameters
    if "mask" in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


class _BoundsOnlyQC:
    """QC method that discards everything outside bounds."""

    def __init__(self, bounds_mask: np.ndarray):
        self._bounds_mask = bounds_mask

    def __call__(self, wsi: sf.WSI) -> np.ndarray:
        return self._bounds_mask


class _MaskAwareQC:
    """Wrap a QC method and pass `mask=` only if supported."""

    def __init__(self, qc_method, mask: np.ndarray):
        self._qc_method = qc_method
        self._mask = mask

    def __call__(self, wsi: sf.WSI) -> np.ndarray:
        if _qc_accepts_mask_arg(self._qc_method):
            return self._qc_method(wsi, mask=self._mask)
        return self._qc_method(wsi)


def tissue_mask_from_svs(
    svs_path: str | Path,
    max_w_h: int,
    mpp: float = 0.24641899602641976,
    tile_px: int = DEFAULT_TILE_PX,
    tile_um: int = DEFAULT_TILE_UM,
    gaussian_sigma: float = 3.0,
    gaussian_threshold: float = 0.2,
    bounds: Optional[Tuple[int, int, int, int]] = None,
    scan_type: str =None,
) -> np.ndarray:
    """Return a tissue mask for the SVS slide using SafeOtsu.

    Args:
        svs_path: Path to the SVS slide.
        max_w_h: Target maximum width or height (pixels) for the mask.

    Args:
        bounds: Optional (x0, y0, x1, y1) bounds in level-0 pixels.
            If provided, Otsu thresholding is restricted to this region
            and areas outside are treated as background.

    Returns:
        A uint8 numpy array where 255 indicates tissue.
    """

    _configure_slideflow_environment()

    slide_path = Path(svs_path)
    if not slide_path.exists():
        raise FileNotFoundError(f"SVS file not found: {slide_path}")
    if max_w_h <= 0:
        raise ValueError("max_w_h must be a positive integer")

    logger.info("Loading slide: {}", slide_path)
    wsi = sf.WSI(str(slide_path), tile_px=int(tile_px), tile_um=int(tile_um), mpp=mpp)

    level_dims = wsi.slide.level_dimensions
    chosen_level = _pick_level_by_max_w_h(level_dims, max_w_h)
    logger.info(
        "Slide levels: {} | chosen level: {} ({}x{})",
        len(level_dims),
        chosen_level,
        level_dims[chosen_level][0],
        level_dims[chosen_level][1],
    )

    logger.info("Running target max width/height: {}", max_w_h)
    
    qc_methods = None
    if scan_type is not None:
        logger.info("Scan type provided: {}", scan_type)
        if scan_type.lower() == "unstained":
            logger.info("Using Gaussian QC for unstained slide")
            qc_methods = [sfqc.Gaussian(sigma=gaussian_sigma, threshold=gaussian_threshold), SafeOtsu(slide_level=chosen_level, max_thumb_px=max_w_h)]
        elif scan_type.lower() == "h&e":
            logger.info("Using SafeOtsu QC for H&E slide")
            qc_methods = [SafeOtsu(slide_level=chosen_level, max_thumb_px=max_w_h)]
    
    if qc_methods is None:
        logger.info("No scan type provided or unrecognized scan type; using SafeOtsu QC")
        qc_methods = [SafeOtsu(slide_level=chosen_level, max_thumb_px=max_w_h)]

    if bounds is not None:
        bounds_mask = _bounds_to_level_mask(
            bounds_l0=bounds,
            base_dims=level_dims[0],
            level_dims=level_dims[chosen_level],
        )
        qc_pipeline = [_BoundsOnlyQC(bounds_mask)]
        qc_pipeline.extend(_MaskAwareQC(m, bounds_mask) for m in qc_methods)
        _preview = wsi.qc(qc_pipeline)
    else:
        _preview = wsi.qc(qc_methods)

    discard_mask = np.array(wsi.qc_mask, dtype=bool)
    if discard_mask.size == 0:
        raise RuntimeError("QC mask generation failed (empty mask).")

    tissue_mask = ~discard_mask
    tissue_pct = float(tissue_mask.mean()) * 100.0
    tissue_mask = tissue_mask.astype(np.uint8) * 255

    logger.info(
        "Tissue mask ready: shape={} dtype={} tissue={:.1f}%",
        tissue_mask.shape,
        tissue_mask.dtype,
        tissue_pct,
    )

    return tissue_mask
