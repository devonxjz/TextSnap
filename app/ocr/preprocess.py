from collections.abc import Callable
from math import ceil, log1p, pi

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from app.ocr.types import Preprocessing

LOG_ALPHA = 9
# shortcut: Demo thresholds, calibrate on labeled photos before Sprint 4 acceptance.
DARK_MEDIAN = 90
UNEVEN_LIGHT_SPREAD = 65
NEAR_BLACK_LEVEL = 24
BRIGHT_INK_LEVEL = 128
SHARPEN_CUTOFF = 0.18  # Cycles per pixel.
LOG_TABLE = tuple(
    round(255 * log1p(LOG_ALPHA * level / 255) / log1p(LOG_ALPHA)) for level in range(256)
)


def preprocess_for_detection(
    source: Image.Image, max_side: int,
) -> tuple[Image.Image, Preprocessing, tuple[int, ...]]:
    working = resize_for_detection(source, max_side)
    gray = working.convert("L")
    histogram = tuple(gray.histogram())
    pixel_count = gray.width * gray.height
    # The bright tail distinguishes light text on a dark canvas from underexposed paper.
    if sum(histogram[:NEAR_BLACK_LEVEL]) * 10 >= 9 * pixel_count and (
        sum(histogram[BRIGHT_INK_LEVEL:]) * 100 >= pixel_count
    ):
        return invert_text_polarity(gray), Preprocessing(method="invert"), histogram

    pixels = np.asarray(gray)
    rows = np.array_split(pixels, min(4, gray.height), axis=0)
    medians = [np.median(tile) for row in rows for tile in np.array_split(row, min(4, gray.width), axis=1)]
    low, high = np.percentile(medians, (10, 90))
    if high - low > UNEVEN_LIGHT_SPREAD:
        levels = pixels.astype(np.float32)
        sigma = max(1, min(gray.size) * 0.02)
        background = gaussian_frequency_filter(levels, sigma).clip(0, 255)
        reflectance = np.log1p(levels) - np.log1p(background)
        enhanced = cv2.normalize(reflectance, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        return Image.fromarray(enhanced).convert("RGB"), Preprocessing(method="retinex"), histogram
    if sum(histogram[:DARK_MEDIAN]) * 2 > pixel_count:
        return working.point(LOG_TABLE * 3), Preprocessing(method="log"), histogram
    return working, Preprocessing(), histogram


def sharpen_for_ocr(image: Image.Image) -> Image.Image:
    # Only lifts faint punctuation dots before thresholding in ui_text; sharpening hurt recognition.
    levels = np.asarray(image, dtype=np.float32)
    detail = _filter_frequencies(levels, 8, _butterworth_high_pass)
    filtered = levels + 0.7 * detail
    return Image.fromarray(np.rint(filtered).clip(0, 255).astype(np.uint8))


def _butterworth_high_pass(frequency_squared: NDArray[np.float32]) -> NDArray[np.float32]:
    frequency_fourth = frequency_squared ** 2
    return frequency_fourth / (frequency_fourth + SHARPEN_CUTOFF ** 4)


def gaussian_frequency_filter(
    levels: NDArray[np.float32], sigma: float,
) -> NDArray[np.float32]:
    return _filter_frequencies(
        levels, ceil(4 * sigma), lambda frequency_squared: np.exp(-2 * (pi * sigma) ** 2 * frequency_squared),
    )


def _filter_frequencies(
    levels: NDArray[np.float32], padding: int,
    frequency_response: Callable[[NDArray[np.float32]], NDArray[np.float32]],
) -> NDArray[np.float32]:
    # Reflect the borders so the FFT does not treat opposite edges as adjacent pixels.
    height, width = levels.shape[:2]
    padded_height = cv2.getOptimalDFTSize(height + 2 * padding)
    padded_width = cv2.getOptimalDFTSize(width + 2 * padding)
    border = ((padding, padded_height - height - padding), (padding, padded_width - width - padding))
    padded = np.pad(levels, border if levels.ndim == 2 else (*border, (0, 0)), mode="reflect")
    fy = np.fft.fftfreq(padded_height).astype(np.float32)
    fx = np.fft.rfftfreq(padded_width).astype(np.float32)
    response = frequency_response(fy[:, None] ** 2 + fx ** 2)
    spectrum = np.fft.rfft2(padded, axes=(0, 1))
    spectrum *= response if levels.ndim == 2 else response[:, :, None]
    filtered = np.fft.irfft2(spectrum, s=(padded_height, padded_width), axes=(0, 1))
    return filtered[padding:padding + height, padding:padding + width]


def invert_text_polarity(image: Image.Image) -> Image.Image:
    return ImageOps.invert(image.convert("L")).convert("RGB")


def resize_for_detection(source: Image.Image, max_side: int) -> Image.Image:
    if max_side < 1:
        raise ValueError("The detector side limit must be positive.")
    longest_side = max(source.size)
    if longest_side <= max_side:
        return source

    scale = max_side / longest_side
    size = (max(1, round(source.width * scale)), max(1, round(source.height * scale)))
    return source.resize(size, Image.Resampling.BILINEAR)
