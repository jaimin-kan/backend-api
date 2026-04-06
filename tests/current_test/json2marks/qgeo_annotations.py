############################################################
#################### json2marks (1.3.1) ####################
############################################################

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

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


class QAnnotationType(str, Enum):
    qc = "qc"
    his = "his"
    phi = "phi"
    geojson = "geojson"


def _normalize_type(t: Union[str, QAnnotationType]) -> QAnnotationType:
    if isinstance(t, QAnnotationType):
        return t
    try:
        return QAnnotationType(str(t).lower())
    except Exception as e:
        raise ValueError(f"Unsupported annotation type: {t!r}") from e


def _looks_like_geojson_dict(data: Any) -> bool:
    return isinstance(data, dict) and data.get("type") in {"FeatureCollection", "Feature"}


def _close_ring(coords: List[List[float]]) -> List[List[float]]:
    if not coords:
        return coords
    if coords[0] != coords[-1]:
        coords = coords + [coords[0]]
    return coords


def _feature_layer_id(feature: Dict[str, Any], fallback: str) -> str:
    """Decide layer identifier.

    Matches the logic in project/json_read_geo.py:
      feature["id"] -> properties["label"] -> properties["roi_id"] -> properties["name"] -> fallback
    """
    if feature.get("id") is not None:
        return str(feature["id"])
    props = feature.get("properties") or {}
    if isinstance(props, dict):
        for k in ("label", "roi_id", "name"):
            if props.get(k) is not None:
                return str(props[k])
    return fallback


def _polygon_to_area_coords(rings: Any) -> Optional[Tuple[List[List[float]], List[List[List[float]]]]]:
    """Convert GeoJSON Polygon coords into (outer, holes) for cv2 drawing."""
    if not isinstance(rings, list) or not rings or not rings[0]:
        return None
    outer = _close_ring(rings[0])
    holes: List[List[List[float]]] = []
    for h in rings[1:]:
        if isinstance(h, list) and len(h) >= 3:
            holes.append(_close_ring(h))
    return outer, holes


@dataclass
class QGeoAnnotations:
    """Smart wrapper around annotation JSONs that normalizes them to GeoJSON.

    - If input type is `geojson`, loads directly.
    - Otherwise converts to GeoJSON (using the appropriate converter), then uses
      `project.json_read_geo` for downstream operations.
    """

    input_path: str
    input_type: QAnnotationType
    geojson_path: str

    # caches
    _geojson_data: Optional[Dict[str, Any]] = None
    _layers_cache: Optional[List[str]] = None
    _parameters_cache: Optional[Dict[str, Any]] = None
    _areas_by_layer: Optional[Dict[str, List[Tuple[List[List[float]], List[List[List[float]]]]]]] = None

    def __init__(
        self,
        json_path: str,
        annotation_type: Union[str, QAnnotationType],
        *,
        geojson_output_path: Optional[str] = None,
        force_reconvert: bool = False,
    ) -> None:
        self.input_path = json_path
        self.input_type = _normalize_type(annotation_type)

        if not os.path.exists(self.input_path):
            raise FileNotFoundError(self.input_path)

        # If user says geojson but file isn't geojson, we can still detect and proceed.
        if self.input_type == QAnnotationType.geojson:
            self.geojson_path = self.input_path
            self._invalidate_cache()
            return

        # Convert -> geojson
        self.geojson_path = self._convert_to_geojson(
            self.input_path,
            self.input_type,
            output_path=geojson_output_path,
            force=force_reconvert,
        )

        self._invalidate_cache()

    def _invalidate_cache(self) -> None:
        self._geojson_data = None
        self._layers_cache = None
        self._parameters_cache = None
        self._areas_by_layer = None

    # -----------------
    # Conversion
    # -----------------
    def _convert_to_geojson(
        self,
        input_path: str,
        input_type: QAnnotationType,
        *,
        output_path: Optional[str],
        force: bool,
    ) -> str:
        from .converters.registry import get_geojson_converter, maybe_reuse_existing_geojson

        if output_path is None:
            base, _ = os.path.splitext(input_path)
            output_path = base + "_q.geojson"

        if (not force) and maybe_reuse_existing_geojson(output_path):
            logger.info(f"Using existing converted GeoJSON: {output_path}")
            return output_path

        converter = get_geojson_converter(input_type.value)
        logger.info(f"Converting {input_type.value} -> geojson via {converter.__class__.__name__}")
        return converter.convert(input_path, output_path).output_path

    # -----------------
    # GeoJSON-backed APIs
    # -----------------
    def load_geojson(self) -> Dict[str, Any]:
        if self._geojson_data is None:
            with open(self.geojson_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not _looks_like_geojson_dict(data):
                raise ValueError(f"Not a GeoJSON FeatureCollection: {self.geojson_path}")
            self._geojson_data = data
        return self._geojson_data

    def get_areas(self) -> Tuple[Dict[str, Any], List[str]]:
        """Compatibility helper matching json_read_geo.get_areas.

        Returns (geojson_dict, layer_names).
        """
        data = self.load_geojson()
        return data, self.get_layers()

    def get_layers(self) -> List[str]:
        if self._layers_cache is None:
            data = self.load_geojson()
            layers: List[str] = []
            for i, feature in enumerate(data.get("features", []) or []):
                if not isinstance(feature, dict):
                    continue
                layers.append(_feature_layer_id(feature, f"feature_{i}"))
            self._layers_cache = layers
        return list(self._layers_cache)

    def get_parameters(self, *, settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        # Cache only the version without settings; settings can override/patch.
        if self._parameters_cache is None:
            data = self.load_geojson()
            props = data.get("properties") or {}
            img_meta = (props.get("image") or {}) if isinstance(props, dict) else {}
            base = {
                "w": img_meta.get("Width"),
                "h": img_meta.get("Height"),
                "r": img_meta.get("MicronPerPixels"),
                "file_name": img_meta.get("FileName"),
                "compact": False,
            }
            # normalize types best-effort
            try:
                base["w"] = int(base["w"]) if base["w"] is not None else 0
                base["h"] = int(base["h"]) if base["h"] is not None else 0
            except Exception:
                base["w"], base["h"] = 0, 0
            try:
                base["r"] = float(base["r"]) if base["r"] is not None else 1.0
            except Exception:
                base["r"] = 1.0
            if base["file_name"] is None:
                base["file_name"] = "unknown"

            self._parameters_cache = base

        params = dict(self._parameters_cache)
        if settings:
            # settings is intended as fallback/override, mirroring json_read_geo.get_parameters.
            for k in ("w", "h", "r", "file_name"):
                if k in settings and settings[k] is not None:
                    params[k] = settings[k]
            if "mpp" in settings and settings.get("r") is None:
                params["r"] = settings["mpp"]
        # final normalization
        try:
            params["w"] = int(params.get("w") or 0)
            params["h"] = int(params.get("h") or 0)
        except Exception:
            params["w"], params["h"] = 0, 0
        try:
            params["r"] = float(params.get("r") or 1.0)
        except Exception:
            params["r"] = 1.0
        if not params.get("file_name"):
            params["file_name"] = "unknown"
        return params

    def get_mask(
        self,
        *,
        layers: Optional[Union[str, Sequence[str]]] = None,
        settings: Optional[Dict[str, Any]] = None,
    ):
        """Return (big_image, total_area_um2) using GeoJSON pipeline."""
        return self.to_big_image(layers=layers, settings=settings)

    def _build_areas_index(self) -> None:
        if self._areas_by_layer is not None:
            return

        data = self.load_geojson()
        features = data.get("features", [])
        if not isinstance(features, list):
            features = []

        areas_by_layer: Dict[str, List[Tuple[List[List[float]], List[List[List[float]]]]]] = {}

        for idx, feature in enumerate(features):
            if not isinstance(feature, dict):
                continue

            layer_id = _feature_layer_id(feature, f"feature_{idx}")

            geom = feature.get("geometry") or {}
            if not isinstance(geom, dict):
                continue

            gtype = geom.get("type")
            coords = geom.get("coordinates")

            if gtype == "Polygon":
                area = _polygon_to_area_coords(coords)
                if area:
                    areas_by_layer.setdefault(str(layer_id), []).append(area)

            elif gtype == "MultiPolygon" and isinstance(coords, list):
                for poly_rings in coords:
                    area = _polygon_to_area_coords(poly_rings)
                    if area:
                        areas_by_layer.setdefault(str(layer_id), []).append(area)

        self._areas_by_layer = areas_by_layer

    def to_big_image(
        self,
        *,
        layers: Optional[Union[str, Sequence[str]]] = None,
        settings: Optional[Dict[str, Any]] = None,
        show_progress: bool = False,
    ):
        """Create a full-resolution binary mask + total area.

        This mirrors `json_read_geo.geojson_path_to_big_image` but avoids importing
        `project.json_read_geo` (which may require OpenSlide DLL setup at import).
        """
        import numpy as np  # type: ignore
        import cv2  # type: ignore

        params = self.get_parameters(settings=settings)
        w, h = int(params.get("w") or 0), int(params.get("h") or 0)
        if w <= 0 or h <= 0:
            raise ValueError(
                "Missing image width/height in GeoJSON properties.image; "
                "pass settings={'w':..., 'h':...} or write them into the GeoJSON."
            )

        self._build_areas_index()

        if isinstance(layers, str):
            layer_list = [layers]
        elif layers is None:
            layer_list = None
        else:
            layer_list = [str(x) for x in layers]

        if layer_list is None:
            selected_areas: List[Tuple[List[List[float]], List[List[List[float]]]]] = []
            for arr in (self._areas_by_layer or {}).values():
                selected_areas.extend(arr)
        else:
            selected_areas = []
            for lid in layer_list:
                selected_areas.extend((self._areas_by_layer or {}).get(str(lid), []))

        big_image = np.zeros((h, w, 1), np.uint8)

        iterator: Iterable[Any]
        if show_progress:
            try:
                from tqdm import tqdm  # type: ignore

                iterator = tqdm(selected_areas)
            except Exception:
                iterator = selected_areas
        else:
            iterator = selected_areas

        for outer, holes in iterator:
            if not outer or len(outer) < 3:
                continue
            cnt = [np.array(outer, dtype=np.int32)]
            big_image = cv2.drawContours(big_image, cnt, -1, color=255, thickness=cv2.FILLED)

            if holes:
                cnt_holes = [np.array(hole, dtype=np.int32) for hole in holes if hole and len(hole) >= 3]
                if cnt_holes:
                    big_image = cv2.drawContours(big_image, cnt_holes, -1, color=0, thickness=cv2.FILLED)

        annotation_px = cv2.countNonZero(big_image)
        scale = float(params.get("r") or 1.0)
        total_area = annotation_px * (scale**2)
        return big_image, total_area

    def rotate_geojson(self) -> str:
        """Rotate underlying GeoJSON file 90° clockwise and return new path."""
        import json_read_geo

        rotated_path = json_read_geo.rotate_json(self.geojson_path)
        self.geojson_path = rotated_path
        self._invalidate_cache()
        return rotated_path
