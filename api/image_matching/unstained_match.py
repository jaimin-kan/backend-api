"""
Unstained slide alignment module.

Thin wrapper around modern-ui's run_unstained_pipeline(), copied verbatim into
modern_ui_unstained.py. This is the proven implementation that produces
correct annotation warping for H&E → unstained registration.

Same input/output contract as seq_match.warp_annotations().
"""

import os
import json
import shutil
import time
from pathlib import Path

from loguru import logger

from image_matching.modern_ui_unstained import run_unstained_pipeline


def warp_annotations_unstained(annot_p, target_p, geojson_p, tissue_areas=None,
                               original_json_path=None):
    """Warp annotations from H&E reference to unstained target.

    Uses modern-ui's run_unstained_pipeline() — a proven per-tissue VALIS
    pipeline with HSV tissue detection, global two-pass alignment, and
    per-tissue high-resolution VALIS registration.

    Parameters
    ----------
    annot_p : str
        Path to the H&E reference SVS.
    target_p : str
        Path to the unstained target SVS.
    geojson_p : str
        Path to the converted GeoJSON file (used as fallback if
        original_json_path is not provided).
    tissue_areas : list, optional
        Unused (kept for API compatibility).
    original_json_path : str, optional
        Path to the ORIGINAL Navify QC JSON. Modern-ui's pipeline parses
        this format directly; prefer this over geojson_p when available.

    Returns
    -------
    warped : dict
        Warped GeoJSON data in target coordinate space.
    (w, h) : tuple of int
        Width and height of the target slide.
    """
    t0 = time.perf_counter()
    logger.info(
        "unstained_warp: start | annot='{}' target='{}' geojson='{}'",
        annot_p, target_p, geojson_p,
    )

    # Prefer original Navify QC JSON (modern-ui format) if available
    annotation_path = original_json_path if original_json_path else geojson_p
    logger.info("unstained_warp: using annotation file '{}'", annotation_path)

    # Temp output directory for modern-ui's pipeline
    base_name = os.path.splitext(os.path.basename(target_p))[0]
    output_dir = Path(f"tmp/unstained_{base_name}")
    if output_dir.exists():
        shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = run_unstained_pipeline(
            ref_svs_path=str(annot_p),
            annotation_path=str(annotation_path),
            target_svs_path=str(target_p),
            output_dir=str(output_dir),
            # Skip DeDoDe (neural, slow on CPU) — use CannyDilate first.
            # Matches what modern-ui does in practice via unstained_preprocessor_priority setting.
            preprocessor_priority="CannyDilate,SmoothedGrad,Luminosity",
            unstained_preprocessor_priority="CannyDilate,SmoothedGrad,Luminosity",
            # Enable per-ROI cascade refinement (canny_shift, enhanced_ncc, etc.)
            # This is what modern-ui does after per-tissue VALIS — sub-pixel alignment per ROI.
            unstained_per_roi_refinement=True,
        )

        if not result.get("success"):
            raise RuntimeError(
                f"modern-ui unstained pipeline failed: {result.get('message')}"
            )

        aligned_geojson_path = result.get("aligned_geojson_path")
        if not aligned_geojson_path or not os.path.exists(aligned_geojson_path):
            raise RuntimeError("aligned_geojson_path missing from pipeline result")

        with open(aligned_geojson_path, "r") as f:
            warped = json.load(f)

        # Extract target dimensions from OpenSlide
        import openslide
        slide = openslide.OpenSlide(str(target_p))
        w, h = slide.dimensions
        slide.close()

        logger.info(
            "unstained_warp: finished in {:.1f}s — {} features warped ({})",
            time.perf_counter() - t0,
            len(warped.get("features", [])),
            result.get("message", ""),
        )
        return warped, (w, h)

    except Exception as e:
        logger.exception("unstained_warp: failed with {}: {}", type(e).__name__, e)
        raise
    finally:
        # Cleanup temp files
        try:
            shutil.rmtree(output_dir, ignore_errors=True)
        except Exception:
            pass
