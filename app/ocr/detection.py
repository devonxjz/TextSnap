from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import dist
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.ocr.types import Polygon


@dataclass(frozen=True, slots=True)
class ScoredBox:
    polygon: Polygon
    score: float


def load_detector(
    model_dir: Path, *, cpu_threads: int
) -> Callable[[Image.Image], Sequence[Polygon]]:
    """Load a CPU detector that returns quadrilaterals in the input image space."""
    detect = load_scored_detector(model_dir, cpu_threads=cpu_threads)
    return lambda image: [box.polygon for box in detect(image)]


def load_scored_detector(
    model_dir: Path, *, cpu_threads: int
) -> Callable[[Image.Image], Sequence[ScoredBox]]:
    for name in ("inference.json", "inference.pdiparams", "inference.yml"):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)

    from paddleocr import TextDetection

    detector = TextDetection(
        model_name="PP-OCRv5_mobile_det",
        model_dir=str(model_dir),
        engine="paddle_static",
        engine_config={"device_type": "cpu", "cpu_threads": cpu_threads, "run_mode": "mkldnn"},
    )

    def detect(image: Image.Image) -> list[ScoredBox]:
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        result = detector.predict(bgr, limit_side_len=max(image.size), limit_type="max")[0]
        polygons = []
        for quad, score in zip(result["dt_polys"], result["dt_scores"], strict=True):
            top_left, top_right, bottom_right, bottom_left = (
                (float(x), float(y)) for x, y in quad
            )
            polygons.append(ScoredBox((top_left, top_right, bottom_right, bottom_left), float(score)))
        return polygons

    return detect


def detect_with_morphology(image: Image.Image) -> list[ScoredBox]:
    """Group nearby ink strokes into text candidates with horizontal closing."""
    gray = np.asarray(image.convert("L"))
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if cv2.countNonZero(ink) > ink.size / 2:
        ink = cv2.bitwise_not(ink)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, round(image.width / 110) | 1), 1))
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
    _, _, components, _ = cv2.connectedComponentsWithStats(joined)
    boxes = []
    for x, y, width, height, _ in components[1:]:
        if height < 4 or width < max(8, height * 1.5) or height > image.height / 5:
            continue
        right, bottom = x + width - 1, y + height - 1
        polygon = ((float(x), float(y)), (float(right), float(y)),
                   (float(right), float(bottom)), (float(x), float(bottom)))
        density = cv2.countNonZero(ink[y:y + height, x:x + width]) / (width * height)
        boxes.append(ScoredBox(polygon, density))
    return boxes


def rescan_regions(
    working: Image.Image, source_size: tuple[int, int], polygons: Sequence[Polygon],
) -> tuple[tuple[int, int, int, int], ...]:
    if working.size == source_size or min(source_size) < 8:
        return ()
    if polygons:
        if all(min(dist(box[0], box[3]), dist(box[1], box[2])) >= 20 for box in polygons):
            return ()
    else:
        gray = np.asarray(working.convert("L"))
        # A bounded retry for a missed page needs visible edges to justify four extra tiles.
        edges = cv2.Canny(gray, 40, 100)
        if np.count_nonzero(edges) < max(8, edges.size / 1000):
            return ()

    width, height = source_size
    tile_width, tile_height = (width * 5 + 7) // 8, (height * 5 + 7) // 8
    return tuple(
        (left, top, left + tile_width, top + tile_height)
        for top in (0, height - tile_height) for left in (0, width - tile_width)
    )


def merge_detections(first: Sequence[Polygon], extra: Sequence[Polygon]) -> list[Polygon]:
    accepted = list(first)
    contours = [(contour, cv2.contourArea(contour)) for contour in map(np.float32, accepted)]
    by_area = sorted(((box, np.float32(box)) for box in extra), key=lambda pair: cv2.contourArea(pair[1]), reverse=True)
    for polygon, candidate in by_area:
        area = cv2.contourArea(candidate)
        if area <= 0:
            continue
        for previous, previous_area in contours:
            overlap, _ = cv2.intersectConvexConvex(candidate, previous)
            if overlap > 0 and (
                overlap >= 0.8 * min(area, previous_area)
                or overlap >= 0.5 * (area + previous_area - overlap)
            ):
                break
        else:
            accepted.append(polygon)
            contours.append((candidate, area))
    return accepted
