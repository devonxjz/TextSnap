from collections.abc import Callable, Sequence
from math import ceil, dist, floor
from time import perf_counter
from unicodedata import normalize

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from app.ocr.detection import merge_detections, rescan_regions
from app.ocr.line_cleanup import (
    clean_dark_text, prepare_dark_line, restore_ai_in_repeated_headings, restore_word_spacing,
)
from app.ocr.preprocess import preprocess_for_detection
from app.ocr.types import OcrLine, OcrResult, OcrTimings, Polygon, RescanMode
from app.ocr.ui_layout import UiLayout, find_ui_layout, is_ui_icon, ui_blocks
from app.ocr.ui_text import clean_ui_text, prepare_ui_crops

DEFAULT_CPU_THREADS = 2
DEFAULT_DETECTOR_MAX_SIDE = 960
DEFAULT_RESCAN: RescanMode = "off"
# shortcut: warning thresholds fitted on synthetic pages, refit on labeled phone photos.
BLUR_SHARPNESS = 0.0025  # Laplacian variance over squared contrast of a text crop; below it lines read wrong.
GLARE_LEVEL = 250
GLARE_SHARE = (0.02, 0.5)  # Clipped-white share of a highlight; the paper itself is below or above this band.
CONTRAST_FLOOR = 128  # Crops narrower than this are stretched before recognition; dim pages read wrong otherwise.


def run_ocr(
    source: Image.Image,
    detect: Callable[[Image.Image], Sequence[Polygon]],
    recognize: Callable[[Sequence[Image.Image]], Sequence[str]],
    *,
    detector_max_side: int = DEFAULT_DETECTOR_MAX_SIDE,
    rescan: RescanMode = DEFAULT_RESCAN,
) -> OcrResult:
    """Run OCR on a normalized RGB image and return polygons in its pixel space."""
    started = perf_counter()
    working, preprocessing, input_histogram = preprocess_for_detection(source, detector_max_side)
    layout = find_ui_layout(source) if preprocessing.method == "original" else None
    preprocessed = perf_counter()
    detected = detect(working)
    detected_at = perf_counter()

    polygons = [_to_source(polygon, working.size, source.size) for polygon in detected]
    regions = rescan_regions(working, source.size, detected) if rescan != "off" else ()
    if regions:
        extra = _detect_tiles(source, regions, detect, detector_max_side)
        polygons = merge_detections(polygons, extra)
    rescanned = perf_counter() if regions else detected_at
    polygons.sort(key=lambda polygon: (sum(y for _, y in polygon), min(x for x, _ in polygon)))
    if layout is not None:
        polygons = [polygon for polygon in polygons if not is_ui_icon(source, polygon, layout)]
    crops = []
    dark_lines = []
    if polygons:
        source_pixels = np.asarray(source)
        if layout is not None:
            crops = [_crop_ui_line(source, source_pixels, polygon, layout) for polygon in polygons]
            crops = prepare_ui_crops(crops, polygons, layout, source.size)
        else:
            crops = [_crop_line(source_pixels, polygon) for polygon in polygons]
            if preprocessing.method == "invert":
                dark_lines = [prepare_dark_line(crop) for crop in crops]
                crops = [crop for crop, _ in dark_lines]
            crops = [_stretch_contrast(crop) for crop in crops]
    cropped = perf_counter()
    recognized_texts = recognize(crops) if crops else ()
    if layout is None and not dark_lines:
        recognized_texts = restore_word_spacing(recognized_texts, crops, recognize)
    recognized = perf_counter() if crops else cropped

    texts: Sequence[str | None] = recognized_texts
    if layout is not None:
        texts = [clean_ui_text(text, crop) for text, crop in zip(recognized_texts, crops, strict=True)]
    elif dark_lines:
        texts = [
            clean_dark_text(text, crop, removed)
            for text, (crop, removed) in zip(recognized_texts, dark_lines, strict=True)
        ]
        texts = restore_ai_in_repeated_headings(texts)
    lines = tuple(
        OcrLine(normalize("NFC", text), polygon)
        for polygon, text in zip(polygons, texts, strict=True)
        if text is not None and text.strip()
    )
    if layout is None:
        page_text = "\n".join(line.text for line in lines)
    else:
        blocks = ui_blocks(lines, layout)
        lines = tuple(line for block in blocks for line in block)
        page_text = "\n\n".join("\n".join(line.text for line in block) for block in blocks)
    warnings = () if lines else ("no_text_detected",)
    if _is_blurred(crops or [working]):
        warnings += ("image_blurred",)
    if _has_glare(input_histogram):
        warnings += ("glare_detected",)
    if _runs_sideways(polygons):
        warnings += ("page_rotated",)
    finished = perf_counter()
    return OcrResult(
        text=page_text,
        lines=lines,
        image_size=source.size,
        preprocessing=preprocessing,
        timings_ms=OcrTimings(
            preprocessing=(preprocessed - started) * 1000,
            detection=(detected_at - preprocessed) * 1000,
            cropping=(cropped - rescanned) * 1000,
            recognition=(recognized - cropped) * 1000,
            assembly=(finished - recognized) * 1000,
            total=(finished - started) * 1000,
            rescan=(rescanned - detected_at) * 1000 if regions else None,
        ),
        warnings=warnings,
        detector_image=working,
        input_histogram=input_histogram,
    )


def _stretch_contrast(crop: Image.Image) -> Image.Image:
    levels = np.asarray(crop.convert("L"), dtype=np.float32)
    low, high = np.percentile(levels, (1, 99))
    if not 8 <= high - low < CONTRAST_FLOOR:
        return crop
    return Image.fromarray(np.rint((levels - low) * 255 / (high - low)).clip(0, 255).astype(np.uint8)).convert("RGB")


def _sharpness(region: Image.Image) -> float | None:
    gray = np.asarray(region.convert("L"), dtype=np.float32)
    contrast = np.percentile(gray, 95) - np.percentile(gray, 5)
    return cv2.Laplacian(gray, cv2.CV_32F).var() / contrast**2 if contrast > 1 else None


def _is_blurred(regions: Sequence[Image.Image]) -> bool:
    scores = [score for score in map(_sharpness, regions) if score is not None]
    return bool(scores) and max(scores) < BLUR_SHARPNESS


def _has_glare(histogram: Sequence[int]) -> bool:
    share = sum(histogram[GLARE_LEVEL:]) / sum(histogram)
    return GLARE_SHARE[0] <= share <= GLARE_SHARE[1]


def _runs_sideways(polygons: Sequence[Polygon]) -> bool:
    # Text lines are wider than tall; a page turned 90° makes most boxes taller than wide.
    tall = 0
    for polygon in polygons:
        xs, ys = zip(*polygon, strict=True)
        tall += max(ys) - min(ys) > max(xs) - min(xs)
    return 2 * tall > len(polygons)


def _to_source(
    polygon: Polygon,
    working_size: tuple[int, int],
    source_size: tuple[int, int],
    offset: tuple[int, int] = (0, 0),
) -> Polygon:
    width, height = source_size
    scale_x, scale_y = width / working_size[0], height / working_size[1]
    left, top = offset
    top_left, top_right, bottom_right, bottom_left = (
        (left + min(max(x * scale_x, 0), width - 1), top + min(max(y * scale_y, 0), height - 1))
        for x, y in polygon
    )
    return top_left, top_right, bottom_right, bottom_left


def _detect_tiles(
    source: Image.Image,
    regions: Sequence[tuple[int, int, int, int]],
    detect: Callable[[Image.Image], Sequence[Polygon]],
    max_side: int,
) -> list[Polygon]:
    found = []
    for left, top, right, bottom in regions:
        tile = source.crop((left, top, right, bottom))
        working, _, _ = preprocess_for_detection(tile, max_side)
        width, height = working.size
        for polygon in detect(working):
            if any(
                (left > 0 and x <= 1) or (right < source.width and x >= width - 2)
                or (top > 0 and y <= 1) or (bottom < source.height and y >= height - 2)
                for x, y in polygon
            ):
                continue
            found.append(_to_source(polygon, working.size, tile.size, (left, top)))
    return found


def _crop_line(source: NDArray[np.uint8], polygon: Polygon) -> Image.Image:
    top_left, top_right, bottom_right, bottom_left = polygon
    width = max(2, round(max(dist(top_left, top_right), dist(bottom_left, bottom_right))))
    height = max(2, round(max(dist(top_left, bottom_left), dist(top_right, bottom_right))))
    padding = max(2, round(height * 0.08))
    right, bottom = padding + width - 1, padding + height - 1
    target = np.float32(
        [(padding, padding), (right, padding), (right, bottom), (padding, bottom)]
    )
    transform = cv2.getPerspectiveTransform(np.float32(polygon), target)
    pixels = cv2.warpPerspective(
        source,
        transform,
        (width + 2 * padding, height + 2 * padding),
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(pixels)


def _crop_ui_line(
    source: Image.Image, pixels: NDArray[np.uint8], polygon: Polygon, layout: UiLayout,
) -> Image.Image:
    xs, ys = zip(*polygon, strict=True)
    if max(xs) >= layout.sidebar_right or max(ys) >= layout.toolbar_bottom:
        return _crop_line(pixels, polygon)
    # Small labels in the horizontal toolbar lose thin strokes under a perspective warp.
    padding = max(2, round((max(ys) - min(ys)) * 0.08))
    box = (max(0, floor(min(xs)) - padding), max(0, floor(min(ys)) - padding),
           min(source.width, ceil(max(xs)) + padding), min(source.height, ceil(max(ys)) + padding))
    return source.crop(box)
