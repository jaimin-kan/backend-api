############################################################
#################### json2marks (1.3.1) ####################
############################################################

#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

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


def _close_ring(coords: List[List[float]]) -> List[List[float]]:
    if not coords:
        return coords
    if coords[0] != coords[-1]:
        coords = coords + [coords[0]]
    return coords


def _path_point_deltas(path_item: Any) -> Tuple[float, float]:
    """Support both legacy list/tuple [dx,dy] and dict {dx,dy}."""
    if isinstance(path_item, (list, tuple)) and len(path_item) >= 2:
        return float(path_item[0]), float(path_item[1])
    if isinstance(path_item, dict):
        if "dx" in path_item and "dy" in path_item:
            return float(path_item["dx"]), float(path_item["dy"])
        # Some sources might store as {0:dx, 1:dy} etc.
        if 0 in path_item and 1 in path_item:
            return float(path_item[0]), float(path_item[1])
    raise ValueError(f"Unsupported path item: {path_item!r}")


def _path_to_points(exterior: Dict[str, Any]) -> List[List[float]]:
    start = exterior.get("start") or {}
    path = exterior.get("path") or []

    x = float(start.get("x", 0))
    y = float(start.get("y", 0))

    points: List[List[float]] = [[x, y]]

    for item in path:
        dx, dy = _path_point_deltas(item)
        x += dx
        y += dy
        points.append([x, y])

    return points


def _ellipse_to_ring(ellipse: Dict[str, Any], *, n: int = 64) -> List[List[float]]:
    center = ellipse.get("center") or {}
    cx = float(center.get("x", 0))
    cy = float(center.get("y", 0))
    a = float(ellipse.get("a", 0))
    b = float(ellipse.get("b", 0))

    if a <= 0 or b <= 0:
        return []

    pts: List[List[float]] = []
    for i in range(n):
        t = 2.0 * math.pi * (i / n)
        pts.append([cx + a * math.cos(t), cy + b * math.sin(t)])
    return _close_ring(pts)


def _iter_regions_and_ellipses(annotation: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract regions/ellipses across all areas in an annotation."""
    regions: List[Dict[str, Any]] = []
    ellipses: List[Dict[str, Any]] = []

    areas = annotation.get("areas") or []
    if isinstance(areas, dict):
        areas = [areas]

    for area in areas:
        if not isinstance(area, dict):
            continue

        r = area.get("regions")
        if isinstance(r, dict):
            r = [r]
        if isinstance(r, list):
            for item in r:
                if isinstance(item, dict) and item.get("exterior") is not None:
                    regions.append(item)

        e = area.get("ellipses")
        if isinstance(e, dict):
            e = [e]
        if isinstance(e, list):
            for item in e:
                if isinstance(item, dict):
                    ellipses.append(item)

    return regions, ellipses


def standard_to_geojson(source_json: Dict[str, Any]) -> Dict[str, Any]:
    """Convert 'standard/phi-like' annotations JSON -> GeoJSON FeatureCollection.

    Supports inputs like:
      - data/exmp_standard/qcyte_standard_annotation_format.json (layerName + dx/dy)
      - phi-like variants that store path items as [dx, dy]

    Geometry mapping:
      - regions -> Polygon (outer + holes)
      - ellipses -> Polygon approximation
    """
    annotations = source_json.get("annotations") or []
    if not isinstance(annotations, list):
        raise TypeError("Expected 'annotations' to be a list")

    size = source_json.get("size") or {}
    width = size.get("width")
    height = size.get("height")
    scale = size.get("scale")

    features: List[Dict[str, Any]] = []

    for annot_idx, annot in enumerate(annotations):
        if not isinstance(annot, dict):
            continue

        layer_name = annot.get("layerName")
        if layer_name is None:
            layer_name = annot.get("layer_name")

        regions, ellipses = _iter_regions_and_ellipses(annot)

        # Regions
        for reg_idx, region in enumerate(regions):
            exterior = region.get("exterior")
            if not isinstance(exterior, dict):
                continue

            outer = _close_ring(_path_to_points(exterior))
            if len(outer) < 4:
                continue

            holes: List[List[List[float]]] = []
            for h in region.get("holes") or []:
                if isinstance(h, dict):
                    ring = _close_ring(_path_to_points(h))
                    if len(ring) >= 4:
                        holes.append(ring)

            features.append(
                {
                    "type": "Feature",
                    "id": f"{layer_name}:{annot_idx}:region:{reg_idx}",
                    "properties": {
                        "layer": layer_name,
                        "layer_index": annot_idx,
                        "kind": "region",
                        "source": "phi",
                    },
                    "geometry": {"type": "Polygon", "coordinates": [outer] + holes},
                }
            )

        # Ellipses
        for el_idx, el in enumerate(ellipses):
            ring = _ellipse_to_ring(el)
            if len(ring) < 4:
                continue
            features.append(
                {
                    "type": "Feature",
                    "id": f"{layer_name}:{annot_idx}:ellipse:{el_idx}",
                    "properties": {
                        "layer": layer_name,
                        "layer_index": annot_idx,
                        "kind": "ellipse",
                        "source": "phi",
                    },
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            )

    geojson: Dict[str, Any] = {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "image": {
                "Width": width,
                "Height": height,
                "MicronPerPixels": scale,
                "FileName": source_json.get("name"),
            }
        },
    }
    return geojson


def phi_to_geojson(input_path: str, output_path: Optional[str] = None) -> str:
    logger.info(f"Reading annotation JSON: {input_path}")
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    out = standard_to_geojson(data)

    if not output_path:
        base, _ = os.path.splitext(input_path)
        output_path = base + "_q.geojson"

    logger.info(f"Writing GeoJSON: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    return output_path
