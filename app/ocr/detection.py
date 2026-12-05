from collections.abc import Callable, Sequence
from math import dist
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.ocr.types import Polygon


def load_detector(
    model_dir: Path, *, cpu_threads: int
) -> Callable[[Image.Image], Sequence[Polygon]]:
    """Load a CPU detector that returns quadrilaterals in the input image space."""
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

    def detect(image: Image.Image) -> list[Polygon]:
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        result = detector.predict(bgr, limit_side_len=max(image.size), limit_type="max")[0]
        polygons = []
        for quad in result["dt_polys"]:
            top_left, top_right, bottom_right, bottom_left = (
                (float(x), float(y)) for x, y in quad
            )
            polygons.append((top_left, top_right, bottom_right, bottom_left))
        return polygons

    return detect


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
