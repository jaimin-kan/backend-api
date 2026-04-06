import os
import cv2
import json
import numpy as np
from loguru import logger
from typing import Any, Dict, List, Optional


def geojson_path_to_big_image(geojson_path, layers=None, settings=None):
    """Load a GeoJSON file and return the mask image for the requested layers.

    Returns
    -------
    big_image : numpy array (H, W, 3) uint8
    area : int  total annotation area in pixels
    """
    with open(geojson_path, 'r') as f:
        df = json.load(f)

    return get_by_layer(df, settings, layers)


def get_by_layer(df, settings, layers):
    """Generate mask for requested layers from GeoJSON FeatureCollection."""
    w, h, mpp, file_name = get_parameters(df, None, settings)
    if w is None or h is None:
        logger.error("Cannot determine image dimensions from GeoJSON properties")
        return np.zeros((100, 100, 3), dtype=np.uint8), 0

    big_image = np.ones((h, w, 3), dtype=np.uint8) * 255
    areas = get_coor_areas(df, layers)
    total_area = mark_image_simple(big_image, areas)
    return big_image, total_area


def get_areas(json_path):
    """Load GeoJSON file and return (data_dict, layer_names)."""
    with open(json_path, 'r') as f:
        df = json.load(f)
    layer_names = get_layers_names(df)
    return df, layer_names


def get_layers_names(df):
    """Return list of layer IDs available in GeoJSON."""
    layers = set()
    for feature in df.get('features', []):
        lid = _feature_layer_id(feature)
        if lid is not None:
            layers.add(str(lid))
    return sorted(layers)


def _feature_layer_id(feature):
    """Decide layer identifier.
    Priority: properties.roi_id -> feature.roi_id -> properties.label -> properties.id -> properties.name
    """
    props = feature.get('properties', {})
    # Check properties.roi_id first (where batch layer IDs like CLUSTER:1, AID:5 live)
    if 'roi_id' in props and props['roi_id'] is not None:
        return props['roi_id']
    # Then check feature-level roi_id
    if 'roi_id' in feature:
        return feature['roi_id']
    # Fallback to other property keys
    for key in ('label', 'id', 'name'):
        if key in props and props[key] is not None:
            return props[key]
    return None


def get_coor_areas(df, layers=None):
    """Extract areas from GeoJSON FeatureCollection.

    Returns list of [outer_ring, [hole_rings...]]
    """
    areas = []
    for i, feature in enumerate(df.get('features', [])):
        lid = _feature_layer_id(feature)
        if lid is None:
            lid = str(i)
        if layers is not None and str(lid) not in [str(l) for l in layers]:
            continue

        geom = feature.get('geometry', {})
        geom_type = geom.get('type', '')
        coords = geom.get('coordinates', [])

        if geom_type == 'Polygon':
            area_data = _polygon_to_area_coords(coords)
            if area_data:
                areas.append(area_data)
        elif geom_type == 'MultiPolygon':
            for polygon_coords in coords:
                area_data = _polygon_to_area_coords(polygon_coords)
                if area_data:
                    areas.append(area_data)

    return areas


def _polygon_to_area_coords(rings):
    """Convert GeoJSON Polygon coordinates to [outer, [holes...]] format."""
    if not rings or len(rings) == 0:
        return None
    outer = _close_ring(rings[0])
    holes = [_close_ring(r) for r in rings[1:]] if len(rings) > 1 else []
    return [outer, holes]


def _close_ring(coords):
    """Ensure ring closure for drawing consistency."""
    if not coords:
        return coords
    coords = [list(c[:2]) for c in coords]
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    return coords


def mark_image_simple(big_image, areas):
    """Draw annotation areas onto big_image. Returns total area in pixels."""
    total_area = 0
    colors = [
        (0, 0, 255), (0, 255, 0), (255, 0, 0),
        (255, 255, 0), (0, 255, 255), (255, 0, 255),
        (128, 0, 0), (0, 128, 0), (0, 0, 128),
    ]

    for idx, area_data in enumerate(areas):
        outer_ring, holes = area_data
        color = colors[idx % len(colors)]

        outer_pts = np.array([[int(round(p[0])), int(round(p[1]))] for p in outer_ring], dtype=np.int32)
        if len(outer_pts) < 3:
            continue

        cv2.fillPoly(big_image, [outer_pts], color)
        total_area += cv2.contourArea(outer_pts)

        for hole in holes:
            hole_pts = np.array([[int(round(p[0])), int(round(p[1]))] for p in hole], dtype=np.int32)
            if len(hole_pts) >= 3:
                cv2.fillPoly(big_image, [hole_pts], (255, 255, 255))
                total_area -= cv2.contourArea(hole_pts)

    return max(0, int(total_area))


def get_parameters(df, sizes=None, settings=None):
    """Extract image parameters from GeoJSON properties.

    Returns (width, height, mpp, file_name)
    """
    w = h = mpp = file_name = None

    # Try GeoJSON properties.image
    props = df.get('properties', {})
    img_props = props.get('image', {})
    if img_props:
        w = img_props.get('Width')
        h = img_props.get('Height')
        mpp = img_props.get('MicronPerPixels')
        file_name = img_props.get('FileName')

    # Fallback to settings
    if settings and isinstance(settings, dict):
        if w is None:
            w = settings.get('w')
        if h is None:
            h = settings.get('h')
        if mpp is None:
            mpp = settings.get('r') or settings.get('mpp')
        if file_name is None:
            file_name = settings.get('file_name')

    # Fallback to sizes tuple
    if sizes is not None and len(sizes) >= 2:
        if w is None:
            w = sizes[0]
        if h is None:
            h = sizes[1]

    # Convert to int
    if w is not None:
        w = int(w)
    if h is not None:
        h = int(h)

    return w, h, mpp, file_name


def get_annot_image(path, target_h=6000):
    """Load a slide image and return (PIL image, large_w, large_h, new_w, new_h)."""
    from PIL import Image

    ext = os.path.splitext(path)[1].lower()
    if ext in ('.svs', '.ndpi', '.mrxs', '.scn', '.bif'):
        import openslide
        slide = openslide.OpenSlide(path)
        large_w, large_h = slide.dimensions
        ds_img = slide_to_scaled_pil_image(slide, target_h)
        slide.close()
    elif ext in ('.tif', '.tiff'):
        from tifffile import TiffFile
        ds_img, large_w, large_h = tiff_slide_to_scaled_pil_image(path, target_h)
    else:
        img = Image.open(path)
        large_w, large_h = img.size
        ds_img = img.resize((int(large_w * target_h / large_h), target_h), Image.LANCZOS)

    new_w, new_h = ds_img.size
    return ds_img, large_w, large_h, new_w, new_h


def slide_to_scaled_pil_image(slide, target_h):
    """Downscale an openslide object to target height."""
    from PIL import Image
    w, h = slide.dimensions
    new_w = int(w * target_h / h)
    best_level = slide.get_best_level_for_downsample(h / target_h)
    level_dims = slide.level_dimensions[best_level]
    region = slide.read_region((0, 0), best_level, level_dims).convert('RGB')
    return region.resize((new_w, target_h), Image.LANCZOS)


def tiff_slide_to_scaled_pil_image(path, target_h):
    """Load a TIFF and downscale to target height."""
    from PIL import Image
    from tifffile import TiffFile

    with TiffFile(path) as tif:
        page = tif.pages[0]
        img_array = page.asarray()

    large_h, large_w = img_array.shape[:2]
    new_w = int(large_w * target_h / large_h)
    pil_img = Image.fromarray(img_array).convert('RGB')
    ds_img = pil_img.resize((new_w, target_h), Image.LANCZOS)
    return ds_img, large_w, large_h


def rotate_roi_coordinates(data):
    """Rotate GeoJSON coordinates 90 degrees clockwise."""
    img_props = data.get('properties', {}).get('image', {})
    old_w = img_props.get('Width', 0)
    old_h = img_props.get('Height', 0)

    def rot_point(pt):
        x, y = pt[0], pt[1]
        new_x = y
        new_y = (old_w - 1) - x
        return [new_x, new_y] + list(pt[2:])

    def rot_ring(ring):
        return [rot_point(pt) for pt in ring]

    def rot_polygon(poly_coords):
        return [rot_ring(ring) for ring in poly_coords]

    for feature in data.get('features', []):
        geom = feature.get('geometry', {})
        geom_type = geom.get('type', '')
        if geom_type == 'Polygon':
            geom['coordinates'] = rot_polygon(geom['coordinates'])
        elif geom_type == 'MultiPolygon':
            geom['coordinates'] = [rot_polygon(p) for p in geom['coordinates']]

    # Swap width/height in properties
    if 'image' in data.get('properties', {}):
        data['properties']['image']['Width'] = old_h
        data['properties']['image']['Height'] = old_w

    return data


def rotate_json(file_path):
    """Rotate a GeoJSON file 90 degrees and save as _rotated.geojson."""
    with open(file_path, 'r') as f:
        data = json.load(f)

    data = rotate_roi_coordinates(data)

    base_dir = os.path.dirname(file_path)
    extracted_dir = os.path.join(base_dir, '.extracted')
    os.makedirs(extracted_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(file_path))[0]
    out_path = os.path.join(extracted_dir, f"{base_name}_rotated.geojson")

    with open(out_path, 'w') as f:
        json.dump(data, f)

    logger.info(f"Rotated GeoJSON saved to {out_path}")
    return out_path


def set_geojson_properties(geojson_path, properties, output_path=None, *, merge=True):
    """Set or merge properties in a GeoJSON file."""
    with open(geojson_path, 'r') as f:
        data = json.load(f)

    if merge:
        existing = data.get('properties', {})
        existing.update(properties)
        data['properties'] = existing
    else:
        data['properties'] = properties

    save_path = output_path or geojson_path
    with open(save_path, 'w') as f:
        json.dump(data, f, default=_json_sanitize)

    logger.info(f"GeoJSON properties saved to {save_path}")


def get_geojson_properties(geojson_path):
    """Return the top-level properties dict from a GeoJSON file."""
    with open(geojson_path, 'r') as f:
        data = json.load(f)
    return data.get('properties', {})


def _json_sanitize(value):
    """Convert common non-JSON-native types to builtins."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)
