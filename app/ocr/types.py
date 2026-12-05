from dataclasses import asdict, dataclass
from typing import Literal, TypeAlias

from PIL import Image

Point: TypeAlias = tuple[float, float]
Polygon: TypeAlias = tuple[Point, Point, Point, Point]
RescanMode: TypeAlias = Literal["off", "on", "sharpen"]


@dataclass(frozen=True, slots=True)
class OcrLine:
    text: str
    polygon: Polygon


@dataclass(frozen=True, slots=True)
class Preprocessing:
    method: str = "original"
    perspective_corrected: bool = False


@dataclass(frozen=True, slots=True)
class OcrTimings:
    preprocessing: float
    detection: float
    cropping: float
    recognition: float
    assembly: float
    total: float
    rescan: float | None = None

    def measured(self) -> dict[str, float]:
        return {name: value for name, value in asdict(self).items() if value is not None}


@dataclass(frozen=True, slots=True)
class OcrResult:
    text: str
    lines: tuple[OcrLine, ...]
    image_size: tuple[int, int]
    preprocessing: Preprocessing
    timings_ms: OcrTimings
    warnings: tuple[str, ...]
    detector_image: Image.Image
    input_histogram: tuple[int, ...]
