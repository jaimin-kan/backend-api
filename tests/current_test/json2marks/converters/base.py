############################################################
#################### json2marks (1.3.1) ####################
############################################################

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ConversionResult:
    input_path: str
    output_path: str
    converted: bool


class BaseGeoJSONConverter(ABC):
    """Convert an annotation JSON into a GeoJSON FeatureCollection on disk."""

    source_type: str

    @abstractmethod
    def convert(self, input_path: str, output_path: Optional[str] = None) -> ConversionResult:
        raise NotImplementedError


@dataclass(frozen=True)
class PassthroughGeoJSONConverter(BaseGeoJSONConverter):
    """Converter for already-GeoJSON inputs."""

    source_type: str = "geojson"

    def convert(self, input_path: str, output_path: Optional[str] = None) -> ConversionResult:
        # If caller wants a copy, they should do that explicitly.
        if not os.path.exists(input_path):
            raise FileNotFoundError(input_path)
        return ConversionResult(input_path=input_path, output_path=input_path, converted=False)
