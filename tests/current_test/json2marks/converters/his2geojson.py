############################################################
#################### json2marks (1.3.1) ####################
############################################################

#!/usr/bin/env python3
import json
import os
from typing import Any, Dict, List, Optional

try:
    from loguru import logger  # type: ignore
except Exception:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)
    if not logger.handlers:
        _handler = logging.StreamHandler()
        _handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
        logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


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


def _is_ring_closed(coords: List[List[float]]) -> bool:
    return bool(coords) and len(coords) >= 4 and coords[0] == coords[-1]


def _close_ring(coords: List[List[float]]) -> List[List[float]]:
    if not coords:
        return coords
    if coords[0] != coords[-1]:
        coords = coords + [coords[0]]
    return coords


def _looks_like_polygon(coords: List[List[float]]) -> bool:
    # A polygon ring needs >= 4 points (including closure).
    # If it's already closed and has enough points, treat as polygon.
    if len(coords) >= 4 and _is_ring_closed(coords):
        return True
    # If not closed but has >= 3 unique points, we can close it.
    # We'll decide to make it polygon unless it was clearly a line in your data.
    if len(coords) >= 3:
        # If first == last but len<4, it's degenerate anyway; treat as line.
        return True
    return False


def roi_to_geojson(source_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert ROI JSON (your 'received JSON') -> GeoJSON FeatureCollection.

    Expected input schema:
      {
        "fileContainer": {...},
        "ROIContainer": {
          "ROIs": [
            {
              "Id": "AID:1",
              "Label": "ROI_1",
              "ROICoordinate": [[x,y], [x,y], ...],
              "Holes": [
                 [[x,y], ...],
                 ...
              ]
            },
            ...
          ]
        }
      }
    """
    rois = source_json.get("ROIContainer", {}).get("ROIs", [])
    features = []

    for roi in rois:
        roi_id = roi.get("Id")
        label = roi.get("Label")

        outer = roi.get("ROICoordinate") or []
        holes = roi.get("Holes") or []

        # Basic sanity: must be list-of-[x,y]
        if not isinstance(outer, list) or len(outer) == 0:
            continue

        geom: Optional[Dict[str, Any]] = None

        # Decide Polygon vs LineString
        if _looks_like_polygon(outer) and (len(outer) >= 3):
            outer_ring = _close_ring(outer)

            hole_rings = []
            for h in holes:
                if isinstance(h, list) and len(h) >= 3:
                    hole_rings.append(_close_ring(h))

            geom = {
                "type": "Polygon",
                "coordinates": [outer_ring] + hole_rings
            }
        else:
            # Fallback to LineString
            geom = {
                "type": "LineString",
                "coordinates": outer
            }

        feature = {
            "type": "Feature",
            "id": label if label is not None else roi_id,
            "properties": {
                "roi_id": roi_id,
                "label": label,
            },
            "geometry": geom
        }
        features.append(feature)

    # Optionally include metadata from fileContainer
    fc = source_json.get("fileContainer", {})
    geojson = {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "image": {
                "Width": fc.get("Width"),
                "Height": fc.get("Height"),
                "MicronPerPixels": fc.get("MicronPerPixels"),
                "FileName": fc.get("FileName"),
            }
        }
    }
    return geojson


def his_to_geojson(input_path: str, output_path: Optional[str] = None) -> str:
    """CLI-like entrypoint.

    Loads ROI JSON from `input_path`, converts it to GeoJSON, writes it to
    `output_path` (or `<input>_geojson.geojson` when omitted), and returns the
    final output path.
    """
    logger.info(f"Reading ROI JSON: {input_path}")
    if not os.path.exists(input_path):
        logger.error(f"Input file not found: {input_path}")
        raise FileNotFoundError(input_path)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    roi_count = len(data.get("ROIContainer", {}).get("ROIs", []) or [])
    logger.info(f"Loaded ROIs: {roi_count}")

    out = roi_to_geojson(data)
    feature_count = len(out.get("features", []) or [])
    logger.info(f"Created GeoJSON features: {feature_count}")

    if not output_path:
        base, _ = os.path.splitext(input_path)
        output_path = base + "_q.geojson"

    logger.info(f"Writing GeoJSON: {output_path}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    logger.info("Done")

    return output_path





if __name__ == "__main__":
    # Example CLI usage
    import argparse

    p = argparse.ArgumentParser(description="ROI JSON -> GeoJSON converter")
    p.add_argument("input", help="Input ROI JSON file")
    p.add_argument("--output", help="Output GeoJSON file (default: <input>_geojson.geojson)")
    args = p.parse_args()

    try:
        output_path = his_to_geojson(args.input, args.output)
        print(f"Wrote: {output_path}")
    except Exception:
        logger.exception("Conversion failed")
        raise
