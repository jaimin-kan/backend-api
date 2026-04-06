################################################################
#################### image_matching (2.1.2) ####################
################################################################

import os
import sys
import shutil
from pathlib import Path
os.environ["VIPS_CONCURRENCY"] = "4"

def app_dir() -> Path:
    # Folder containing the exe in a frozen build; script folder otherwise
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent

ROOT = app_dir()

OPENSLIDE_BIN = (ROOT / "openslide" / "openslide-win64-20171122" / "bin").resolve()
VIPS_BIN      = (ROOT / "vips" / "vips-dev-8.16" / "bin").resolve()


_dll_handles = []
if hasattr(os, "add_dll_directory"):
    if OPENSLIDE_BIN.exists():
        _dll_handles.append(os.add_dll_directory(str(OPENSLIDE_BIN)))
    if VIPS_BIN.exists():
        _dll_handles.append(os.add_dll_directory(str(VIPS_BIN)))

# Also prepend PATH (pyvips docs recommend setting PATH in-program on Windows)
os.environ["PATH"] = str(VIPS_BIN) + os.pathsep + str(OPENSLIDE_BIN) + os.pathsep + os.environ.get("PATH", "")

import pyvips
pyvips.cache_set_max(0)  # Disables in-memory cache
pyvips.cache_set_max_mem(1000 * 1024 * 1024)

from loguru import logger

from slide_matching import registration

def warp_annotations(annot_p,target_p,geojson_p,scan_types=[None,None],tissue_areas=[None,None]):
    """Warp GeoJSON annotations from `annot_p` coordinate space to `target_p`.
    
    scan_types and tissue_areas are optional parameters that can be used to mask the tissue better.
    
    scan_types: list of scan types to include (e.g. ["H&E", "IHC", "unstained"]) len==2 if provided.
    tissue_areas: list of tissue bounds to include (e.g. [(x0, y0, x1, y1)]) len==2 if provided.
    
    Uses SlideRegistrator registration. Returns the warped GeoJSON object produced by SlideRegistrator.
    """

    t0 = __import__("time").perf_counter()
    logger.info(
        "warp_annotations: start | annot_p='{}' target_p='{}' geojson_p='{}'",
        annot_p,
        target_p,
        geojson_p,
    )

    for label, path in ("annot_p", annot_p), ("target_p", target_p), ("geojson_p", geojson_p):
        if not path:
            logger.warning("warp_annotations: {} is empty/None", label)
            continue
        if not os.path.exists(path):
            logger.warning("warp_annotations: {} does not exist: '{}'", label, path)

    logger.debug(
        "pyvips: VIPS_CONCURRENCY={} | cache_max_mem_bytes={}",
        os.environ.get("VIPS_CONCURRENCY"),
        1000 * 1024 * 1024,
    )

    dst_dir = f"tmp/{os.path.basename(target_p)}"
    registrar = registration.SlideRegistrator(
        src_dir=".",                 # can be anything; we're providing img_list explicitly
        dst_dir=dst_dir,  # temp output dir
        img_list=[annot_p, target_p], # explicit slide paths
        reference_img_f=annot_p,     # must correspond to one of the images (name match is used internally)
        align_to_reference=True,      # optional; aligns directly to the reference
        scan_types=scan_types,
        tissue_areas=tissue_areas,
    )

    logger.info(
        "warp_annotations: registrar created | dst_dir='{}' align_to_reference={} reference='{}'",
        dst_dir,
        True,
        annot_p,
    )

    try:
        t_reg0 = __import__("time").perf_counter()
        logger.info("warp_annotations: registering slides...")
        _, _, error_df = registrar.register()
        t_reg1 = __import__("time").perf_counter()
        logger.info(
            "warp_annotations: registration done in {:.2f}s | error_df={}",
            (t_reg1 - t_reg0),
            "<none>" if error_df is None else f"rows={len(error_df)}",
        )
        # registrar.register_micro(max_non_rigid_registration_dim_px=6000, align_to_reference=True)
        if error_df is not None:
            try:
                # Keep this lightweight; printing full dataframes can be huge.
                logger.debug("warp_annotations: registration error_df columns={}", list(error_df.columns))
            except Exception:
                logger.debug("warp_annotations: registration error_df present but could not introspect")

        anno_slide = registrar.get_slide(annot_p)
        target_slide = registrar.get_slide(target_p)
        logger.debug(
            "warp_annotations: slides loaded | anno='{}' target='{}'",
            getattr(anno_slide, "name", os.path.basename(annot_p)),
            getattr(target_slide, "name", os.path.basename(target_p)),
        )

        t_warp0 = __import__("time").perf_counter()
        logger.info("warp_annotations: warping geojson (non_rigid={})...", True)
        warped = anno_slide.warp_geojson_from_to(
            geojson_f=geojson_p,
            to_slide_obj=target_slide,
            src_slide_level=0,
            src_pt_level=0,
            dst_slide_level=0,
            non_rigid=True,
        )
        t_warp1 = __import__("time").perf_counter()
        logger.info("warp_annotations: warp done in {:.2f}s", (t_warp1 - t_warp0))
        try:
            registration.kill_jvm()
            logger.debug("warp_annotations: JVM killed")
        except Exception as e:
            logger.warning("warp_annotations: kill_jvm failed: {}: {}", type(e).__name__, e)
        
        try:
            # shutil.rmtree(dst_dir, ignore_errors=True)
            logger.debug("warp_annotations: cleaned up temp dir '{}'", dst_dir)
        except Exception as e:
            logger.warning("warp_annotations: cleanup of temp dir '{}' failed: {}: {}", dst_dir, type(e).__name__, e)

        
        t1 = __import__("time").perf_counter()
        logger.info("warp_annotations: finished in {:.2f}s", (t1 - t0))
        return warped,(target_slide.slide_shape_rc[1], target_slide.slide_shape_rc[0])
    except Exception as e:
        logger.exception("warp_annotations: failed with {}: {}", type(e).__name__, e)
        raise
        


