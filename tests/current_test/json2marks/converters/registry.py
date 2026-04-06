############################################################
#################### json2marks (1.3.1) ####################
############################################################

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .base import BaseGeoJSONConverter, ConversionResult, PassthroughGeoJSONConverter


def _looks_like_geojson_dict(data: Any) -> bool:
    return isinstance(data, dict) and data.get("type") in {"FeatureCollection", "Feature"}


@dataclass(frozen=True)
class HisGeoJSONConverter(BaseGeoJSONConverter):
    source_type: str = "his"

    def convert(self, input_path: str, output_path: Optional[str] = None) -> ConversionResult:
        from .his2geojson import his_to_geojson

        if not os.path.exists(input_path):
            raise FileNotFoundError(input_path)

        if output_path is None:
            base, _ = os.path.splitext(input_path)
            output_path = base + "_q.geojson"

        out = his_to_geojson(input_path, output_path)
        return ConversionResult(input_path=input_path, output_path=out, converted=True)


@dataclass(frozen=True)
class QcGeoJSONConverter(HisGeoJSONConverter):
    """QC ROIContainer schema matches HIS; reuse the same conversion."""

    source_type: str = "qc"


@dataclass(frozen=True)
class PhiGeoJSONConverter(BaseGeoJSONConverter):
    source_type: str = "phi"

    def convert(self, input_path: str, output_path: Optional[str] = None) -> ConversionResult:
        from .phi2geojson import phi_to_geojson

        if not os.path.exists(input_path):
            raise FileNotFoundError(input_path)

        if output_path is None:
            base, _ = os.path.splitext(input_path)
            output_path = base + "_q.geojson"

        out = phi_to_geojson(input_path, output_path)
        return ConversionResult(input_path=input_path, output_path=out, converted=True)


def get_geojson_converter(annotation_type: str) -> BaseGeoJSONConverter:
    t = str(annotation_type).lower()
    if t == "geojson":
        return PassthroughGeoJSONConverter()
    if t == "his":
        return HisGeoJSONConverter()
    if t == "qc":
        return QcGeoJSONConverter()
    if t == "phi":
        return PhiGeoJSONConverter()
    raise ValueError(f"No GeoJSON converter registered for: {annotation_type!r}")


def maybe_reuse_existing_geojson(output_path: str) -> bool:
    """Return True if output_path exists and looks like GeoJSON."""
    if not os.path.exists(output_path):
        return False
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            data: Dict[str, Any] = json.load(f)
        return _looks_like_geojson_dict(data)
    except Exception:
        return False
