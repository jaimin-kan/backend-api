# Reconstructed from: image_matching\seq_match.py
# Python 3.9 bytecode reconstruction
 
import os
import sys
import shutil
from pathlib import Path
 
os.environ['VIPS_CONCURRENCY'] = '4'
 
 
def app_dir() -> Path:
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).parent
    return Path(__file__).parent.parent
 
 
ROOT = app_dir()
 
OPENSLIDE_BIN = (ROOT / 'openslide' / 'openslide-win64-20171122' / 'bin').resolve()
VIPS_BIN = (ROOT / 'vips' / 'vips-dev-8.16' / 'bin').resolve()
 
# Register DLL directories for Windows
_dll_handles = []
if hasattr(os, 'add_dll_directory'):
    if OPENSLIDE_BIN.exists():
        _dll_handles.append(os.add_dll_directory(str(OPENSLIDE_BIN)))
    if VIPS_BIN.exists():
        _dll_handles.append(os.add_dll_directory(str(VIPS_BIN)))
 
# Also add to PATH for legacy DLL loading
os.environ['PATH'] = str(VIPS_BIN) + os.pathsep + str(OPENSLIDE_BIN) + os.pathsep + os.environ.get('PATH', '')
 
import pyvips
pyvips.cache_set_max(0)
pyvips.cache_set_max_mem(1048576000)
 
from loguru import logger
 
from valis import registration
 
 
def warp_annotations(annot_p, target_p, geojson_p, scan_types=[None, None], tissue_areas=[None, None]):
    """Warp GeoJSON annotations from annot_p coordinate space to target_p.
 
    Uses Valis registration to align the two slides, then warps GeoJSON
    annotations from the annotation slide to the target slide.
 
    Returns
    -------
    warped_geojson : dict
        The warped GeoJSON data.
    (new_w, new_h) : tuple
        Dimensions of the target slide at the registered level.
    """
    logger.info(f'Starting warp_annotations: annot={annot_p}, target={target_p}, geojson={geojson_p}')
 
    # Create temporary directory structure for Valis
    # Valis expects a directory of images, so we symlink/copy into a temp dir
    import tempfile
    import json
 
    reg_dir = tempfile.mkdtemp(prefix='valis_reg_')
    src_dir = os.path.join(reg_dir, 'slides')
    dst_dir = os.path.join(reg_dir, 'results')
    os.makedirs(src_dir, exist_ok=True)
    os.makedirs(dst_dir, exist_ok=True)
 
    # Copy/link the two slides into the source directory
    annot_name = os.path.basename(annot_p)
    target_name = os.path.basename(target_p)
    annot_link = os.path.join(src_dir, annot_name)
    target_link = os.path.join(src_dir, target_name)
 
    try:
        shutil.copy2(annot_p, annot_link)
    except shutil.SameFileError:
        pass
    try:
        shutil.copy2(target_p, target_link)
    except shutil.SameFileError:
        pass
 
    try:
        # Use VggFD-only matching to match compiled exe behavior (no LightGlue fallback)
        from valis import feature_detectors, feature_matcher
        vgg_matcher = feature_matcher.Matcher()
 
        # Create Valis registrar
        registrar = registration.Valis(
            src_dir=src_dir,
            dst_dir=dst_dir,
            imgs_ordered=True,
            align_to_reference=True,
            reference_img_f=target_name,
            feature_detector_cls=feature_detectors.VggFD,
            matcher=vgg_matcher,
            matcher_for_sorting=vgg_matcher,
        )
 
        # Suppress Valis stdout during registration
        import warnings
        _old_stdout, _old_stderr = sys.stdout, sys.stderr
        _devnull = open(os.devnull, 'w')
        sys.stdout, sys.stderr = _devnull, _devnull
        warnings.filterwarnings('ignore')
        try:
            rigid_registrar, non_rigid_registrar, error_df = registrar.register()
        finally:
            sys.stdout, sys.stderr = _old_stdout, _old_stderr
            _devnull.close()
            warnings.resetwarnings()
        logger.info('Valis registration completed')
 
        # Get the annotation slide object and warp GeoJSON to target
        annot_slide = registrar.get_slide(annot_link)
        target_slide = registrar.get_slide(target_link)
 
        warped_result = annot_slide.warp_geojson_from_to(
            geojson_f=geojson_p,
            to_slide_obj=target_slide,
            non_rigid=False,
        )
 
        # warp_geojson_from_to may return a dict or a file path
        if isinstance(warped_result, dict):
            warped_geojson = warped_result
        elif isinstance(warped_result, (str, os.PathLike)):
            with open(warped_result, 'r') as f:
                warped_geojson = json.load(f)
        else:
            warped_geojson = warped_result
 
        # Get target dimensions
        target_shape = target_slide.slide_dimensions_wh[0]
        new_w, new_h = int(target_shape[0]), int(target_shape[1])
 
        logger.info(f'warp_annotations completed: target dims=({new_w}, {new_h})')
        return warped_geojson, (new_w, new_h)
 
    except Exception as e:
        logger.error(f'warp_annotations failed: {e}')
        raise
    finally:
        try:
            registrar.cleanup()
        except Exception:
            pass
        if os.path.exists(reg_dir):
            try:
                shutil.rmtree(reg_dir)
            except Exception as cleanup_err:
                logger.warning(f'Failed to clean up registration dir: {cleanup_err}')