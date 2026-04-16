############################################################
#################### json2marks (1.3.1) ####################
############################################################

import os
if os.name == 'nt':
    os.add_dll_directory(f'{os.getcwd()}\\openslide\\openslide-win64-20171122\\bin')
import cv2
import PIL
import json
import openslide
import numpy as np
import pandas as pd  # kept to avoid breaking imports elsewhere
from tqdm import tqdm
from loguru import logger
from tifffile import tifffile
from typing import Any, Dict, List, Optional

def geojson_path_to_big_image(geojson_path, layers=None, settings=None):
    """Load a GeoJSON file and return the mask image for the requested layers.

    Parameters
    - geojson_path: path to a GeoJSON FeatureCollection on disk
    - layers: list of layer IDs (strings) to include, or None for all
    - settings: optional dict for fallbacks (e.g. {"w":..., "h":..., "r":...})

    Returns
    - big_image: numpy uint8 mask (H, W, 1) exactly as produced by get_by_layer
    """
    if settings is None:
        settings = {}

    df, _ = get_areas(geojson_path)
    if isinstance(layers, str):
        if layers==".":
            layers=None
        else:
            layers = [layers]

    big_image, _total_area = get_by_layer(df, settings=settings, layers=layers)
    return big_image, _total_area


# ----------------------------
# Slide preview utilities (unchanged)
# ----------------------------
def slide_to_scaled_pil_image(slide, target_h=1500):
    large_w, large_h = slide.dimensions
    new_w = round(target_h * large_w / large_h)
    new_h = target_h
    SCALE_FACTOR = large_h / target_h
    level = slide.get_best_level_for_downsample(SCALE_FACTOR)
    whole_slide_image = slide.read_region((0, 0), level, slide.level_dimensions[level])
    whole_slide_image = whole_slide_image.convert("RGB")
    img = whole_slide_image.resize((new_w, new_h), PIL.Image.Resampling.LANCZOS)
    return img, large_w, large_h, new_w, new_h


def tiff_slide_to_scaled_pil_image(slide, target_h=1500):
    l_h, l_w, c = slide.shape
    new_w = round(target_h * l_w / l_h)
    new_h = target_h
    img = cv2.resize(slide, dsize=(new_w, new_h), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_image = PIL.Image.fromarray(img)
    return pil_image, l_w, l_h, new_w, new_h


def get_annot_image(path, target_h=1500):
    file_type = path.split('.')[-1].lower()
    if "tif" not in file_type:
        slide = openslide.OpenSlide(path)
        return slide_to_scaled_pil_image(slide, target_h=target_h)
    else:
        slide = tifffile.imread(path)
        return tiff_slide_to_scaled_pil_image(slide, target_h=target_h)


# ----------------------------
# Mask drawing (mostly unchanged)
# ----------------------------
def mark_image_simple(big_image, areas):
    """
    areas: list of [outer_ring, [hole_ring1, hole_ring2, ...]]
    - outer_ring: list of [x,y]
    - hole_ring: list of [x,y]
    """
    for i in tqdm(range(len(areas))):
        outer = areas[i][0]
        holes = areas[i][1]

        if not outer or len(outer) < 3:
            continue

        cnt = [np.array(outer, dtype=np.int32)]

        cnt_holes = []
        for hole in holes:
            if hole and len(hole) >= 3:
                cnt_holes.append(np.array(hole, dtype=np.int32))

        # fill outer
        big_image = cv2.drawContours(big_image, cnt, -1, color=255, thickness=cv2.FILLED)
        # fill holes (erase)
        if cnt_holes:
            big_image = cv2.drawContours(big_image, cnt_holes, -1, color=0, thickness=cv2.FILLED)




# ----------------------------
# GeoJSON extraction helpers
# ----------------------------
def _close_ring(coords):
    """Ensure ring closure for drawing consistency."""
    if not coords:
        return coords
    if coords[0] != coords[-1]:
        coords = coords + [coords[0]]
    return coords


def _feature_layer_id(feature):
    """
    Decide layer identifier.
    Priority:
      feature["roi_id"] -> properties["label"] -> properties["id"] -> properties["name"] -> fallback index later
    """
    props = feature.get("properties") or {}
    for k in ("roi_id","label", "name"):
        if props.get(k) is not None:
            return str(props[k])
    if "id" in feature and feature["id"] is not None:
        return str(feature["id"])
    return None


def _polygon_to_area_coords(rings):
    """
    rings: GeoJSON Polygon coordinates = [outer, hole1, hole2, ...]
    returns [outer, [holes...]] in the format mark_image_simple expects.
    """
    if not rings or not isinstance(rings, list) or not rings[0]:
        return None

    outer = _close_ring(rings[0])
    holes = []
    if len(rings) > 1:
        for h in rings[1:]:
            if h and len(h) >= 3:
                holes.append(_close_ring(h))
    return [outer, holes]


# ----------------------------
# Main API (kept names)
# ----------------------------
def get_by_layer(df, settings, layers=None):
    """
    Generate mask for requested layers from GeoJSON.

    df: GeoJSON dict (FeatureCollection)
    sizes: (large_w, large_h, new_w, new_h) like your previous pipeline
    settings: optional dict; may include fallback mpp/width/height/file_name
    layers: list of layer IDs to include (strings), or None for all
    """
    params = get_parameters(df, settings=settings)
    logger.info(f"Parameters: {params}")



    # Prefer metadata from file if present
    large_w = params["w"]
    large_h = params["h"]

    logger.info(f"Allocating mask image of size (h={large_h}, w={large_w})")
    big_image = np.zeros((large_h, large_w, 1), np.uint8)
    

    areas = get_coor_areas(df, layers=layers)
    mark_image_simple(big_image, areas)

    annotation_px = cv2.countNonZero(big_image)
    scale = params["r"]
    total_area = annotation_px * (scale ** 2)  # um^2
    logger.info(f"Total annotation area: {total_area} um^2 (px={annotation_px}, mpp={scale})")

    return big_image, total_area


def get_areas(json_path):
    """
    Load GeoJSON file and return (df, layer_names) to match old signature.
    """
    logger.info(f"Loading GeoJSON: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if data.get("type") != "FeatureCollection":
        logger.warning(f"Input JSON type is {data.get('type')}, expected FeatureCollection.")

    layers = get_layers_names(data)
    logger.info(f"Loaded {len(data.get('features', []))} features; layers={len(layers)}")
    return data, layers


def get_coor_areas(df, layers=None):
    """
    Extract areas from GeoJSON FeatureCollection.

    Returns: list of [outer, [holes...]]
    - No hole pairing required: GeoJSON polygons store holes next to their outer ring.
    """
    features = df.get("features", [])
    if not isinstance(features, list):
        logger.error("GeoJSON missing 'features' list.")
        return []

    layer_set = set(map(str, layers)) if layers is not None else None
    areas = []
    skipped = 0
    kept = 0

    for idx, feature in enumerate(features):
        layer_id = _feature_layer_id(feature) or f"feature_{idx}"

        if layer_set is not None and str(layer_id) not in layer_set:
            continue

        geom = feature.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates")

        if gtype == "Polygon":
            area = _polygon_to_area_coords(coords)
            if area:
                areas.append(area)
                kept += 1
            else:
                skipped += 1

        elif gtype == "MultiPolygon":
            # coords: [ polygon1_rings, polygon2_rings, ... ]
            if not isinstance(coords, list):
                skipped += 1
                continue
            for poly_rings in coords:
                area = _polygon_to_area_coords(poly_rings)
                if area:
                    areas.append(area)
                    kept += 1
                else:
                    skipped += 1

        else:
            # Non-area geometry: ignore for filled mask
            skipped += 1
            continue

    logger.info(f"[get_coor_areas] extracted areas={kept}, skipped={skipped}, requested_layers={layers is not None}")
    return areas


def get_layers_names(df):
    """
    Return list of layer IDs available in GeoJSON.
    """
    layers = []
    for i, feature in enumerate(df.get("features", [])):
        lid = _feature_layer_id(feature) or f"feature_{i}"
        layers.append(str(lid))
    return layers


def get_parameters(df, sizes=None, settings=None):
    """
    GeoJSON version of parameters.

    Tries:
      df["properties"]["image"]["Width"/"Height"/"MicronPerPixels"/"FileName"]
    Falls back to:
      sizes (large_w, large_h, ...)
      settings dict keys: w/h/r/file_name
    """
    settings = settings or {}
    sizes = sizes or (None, None, None, None)

    # Defaults from fallbacks
    fallback_w = settings.get("w") or (sizes[0] if sizes[0] is not None else 0)
    fallback_h = settings.get("h") or (sizes[1] if sizes[1] is not None else 0)
    fallback_r = settings.get("r") or settings.get("mpp") or 1.0
    fallback_name = settings.get("file_name") or "unknown"

    props = df.get("properties") or {}
    img_meta = (props.get("image") or {}) if isinstance(props, dict) else {}

    w = img_meta.get("Width", fallback_w)
    h = img_meta.get("Height", fallback_h)
    r = img_meta.get("MicronPerPixels", fallback_r)
    file_name = img_meta.get("FileName", fallback_name)

    try:
        w = int(w)
        h = int(h)
    except Exception:
        logger.warning(f"[get_parameters] Width/Height not valid ints (w={w}, h={h}); using fallbacks")
        w = int(fallback_w) if fallback_w else 0
        h = int(fallback_h) if fallback_h else 0

    try:
        r = float(r)
    except Exception:
        logger.warning(f"[get_parameters] MicronPerPixels not valid float (r={r}); using fallback {fallback_r}")
        r = float(fallback_r)

    if w <= 0 or h <= 0:
        logger.warning(
            "[get_parameters] Missing image dimensions in GeoJSON metadata. "
            "Mask allocation may fail unless sizes/settings provide w/h."
        )

    return {
        "w": w,                 # px
        "h": h,                 # px
        "r": r,                 # um/px
        "file_name": file_name,
        "compact": False        # kept for compatibility
    }


# ----------------------------
# Optional: rotate utilities adapted to GeoJSON
# ----------------------------
def rotate_roi_coordinates(data):
    """
    Rotate GeoJSON coordinates 90° clockwise:
      (x, y) -> (y, (old_width - 1) - x)

    Keeps function name for compatibility.
    Requires image Width/Height in data["properties"]["image"].
    """
    props = data.get("properties") or {}
    img = props.get("image") or {}

    try:
        old_width = int(img.get("Width"))
        old_height = int(img.get("Height"))
    except Exception:
        logger.error("Error: GeoJSON properties.image.Width/Height missing; can't rotate GeoJSON")
        return data

    def rot_point(pt):
        x, y = pt
        return [y, (old_width - 1) - x]

    def rot_ring(ring):
        return [rot_point(p) for p in ring]

    def rot_polygon(poly_coords):
        # poly_coords: [outer, hole1, ...]
        return [rot_ring(r) for r in poly_coords]

    features = data.get("features", [])
    for f in features:
        geom = f.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates")

        if gtype == "Polygon" and isinstance(coords, list):
            geom["coordinates"] = rot_polygon(coords)

        elif gtype == "MultiPolygon" and isinstance(coords, list):
            geom["coordinates"] = [rot_polygon(poly) for poly in coords]

        elif gtype == "LineString" and isinstance(coords, list):
            geom["coordinates"] = [rot_point(p) for p in coords]

        elif gtype == "MultiLineString" and isinstance(coords, list):
            geom["coordinates"] = [[rot_point(p) for p in line] for line in coords]

        elif gtype == "Point" and isinstance(coords, list) and len(coords) == 2:
            geom["coordinates"] = rot_point(coords)

    # Swap metadata width/height
    img["Width"] = str(old_height)
    img["Height"] = str(old_width)
    props["image"] = img
    data["properties"] = props

    logger.info(f"Rotated GeoJSON coordinates; new Width={img['Width']}, Height={img['Height']}")
    return data


def rotate_json(file_path):
    """
    Rotate a GeoJSON file and save into /.extracted/<name>_rotated.geojson
    Keeps function name for compatibility.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rotated_data = rotate_roi_coordinates(data)

    base_n = os.path.basename(file_path)
    name_no_ext = os.path.splitext(base_n)[0]
    output_file_path = file_path.replace(base_n, '') + f"/.extracted/{name_no_ext}_rotated.geojson"

    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    with open(output_file_path, "w", encoding="utf-8") as f:
        json.dump(rotated_data, f, indent=2)

    logger.info(f"Rotated GeoJSON saved to {output_file_path}")
    return output_file_path


def set_geojson_properties(
    geojson_path: str,
    properties: Dict[str, Any],
    output_path: Optional[str] = None,
    *,
    merge: bool = True,
) -> str:
    """Set (or merge) the top-level `properties` of a GeoJSON FeatureCollection.

    Parameters
    - geojson_path: path to an existing GeoJSON file (FeatureCollection)
    - properties: dict to set on the GeoJSON under key `properties`
    - output_path: optional destination; defaults to overwriting `geojson_path`
    - merge: when True, shallow-merge into existing `properties` (preserves keys
      not provided by `properties`). When False, replaces `properties` entirely.

    Returns
    - Path to the written GeoJSON file.
    """
    logger.info(f"Reading GeoJSON: {geojson_path}")
    if not os.path.exists(geojson_path):
        logger.error(f"GeoJSON file not found: {geojson_path}")
        raise FileNotFoundError(geojson_path)

    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if data.get("type") != "FeatureCollection":
        logger.warning(f"GeoJSON type is {data.get('type')}, expected FeatureCollection")

    if not isinstance(properties, dict):
        raise TypeError("properties must be a dict")

    properties = _json_sanitize(properties)

    if merge:
        existing = data.get("properties")
        if not isinstance(existing, dict):
            existing = {}
        existing.update(properties)
        data["properties"] = existing
    else:
        data["properties"] = properties

    if not output_path:
        output_path = geojson_path

    logger.info(f"Writing GeoJSON with updated properties: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    logger.info("Done")
    return output_path


def get_geojson_properties(geojson_path: str) -> Dict[str, Any]:
    """Return the top-level `properties` dict from a GeoJSON file.

    If the file has no `properties` field, returns an empty dict.
    """
    logger.info(f"Reading GeoJSON: {geojson_path}")
    if not os.path.exists(geojson_path):
        logger.error(f"GeoJSON file not found: {geojson_path}")
        raise FileNotFoundError(geojson_path)

    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if data.get("type") != "FeatureCollection":
        logger.warning(f"GeoJSON type is {data.get('type')}, expected FeatureCollection")

    props = data.get("properties")
    if props is None:
        return {}
    if not isinstance(props, dict):
        raise TypeError("GeoJSON 'properties' must be a dict when present")
    return props

def _json_sanitize(value: Any) -> Any:
    """Convert common non-JSON-native types (e.g., numpy scalars) to builtins."""
    # Avoid hard dependency on numpy
    try:  # pragma: no cover
        import numpy as np  # type: ignore

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:
        pass

    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(v) for v in value]
    return value