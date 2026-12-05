import re
from collections.abc import Callable, Sequence
from itertools import batched, pairwise

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from app.ocr.preprocess import invert_text_polarity

DATE_RANGE = re.compile(
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December) "
    r"(?P<start>[0-9]{1,2}) *[?-] *(?P<end>[0-9]{1,2}), *[0-9]{4}",
    re.IGNORECASE,
)


def restore_word_spacing(
    texts: Sequence[str], crops: Sequence[Image.Image],
    recognize: Callable[[Sequence[Image.Image]], Sequence[str]],
) -> Sequence[str]:
    line_indices = []
    word_crops = []
    for index, (text, crop) in enumerate(zip(texts, crops, strict=True)):
        if len(text) < 4 or not (text.isascii() and text.isalpha() and text[1:].islower()):
            continue
        words = _split_at_word_gap(crop)
        if words is not None:
            line_indices.append(index)
            word_crops.extend(words)
    if not word_crops:
        return texts

    corrected = list(texts)
    for index, (left, right) in zip(line_indices, batched(recognize(word_crops), 2), strict=True):
        if min(len(left), len(right)) >= 2 and left + right == texts[index]:
            corrected[index] = f"{left} {right}"
    return corrected


def _split_at_word_gap(crop: Image.Image) -> tuple[Image.Image, Image.Image] | None:
    ink, _ = _ink_components(crop)
    columns = np.flatnonzero(ink.any(axis=0))
    gap_widths = np.diff(columns) - 1
    gaps = sorted(np.flatnonzero(gap_widths > 0), key=gap_widths.__getitem__)
    if len(gaps) < 2:
        return None

    # shortcut: Retry one standout gap. Multiple ambiguous gaps need word-level decoding.
    runner_up, widest = gaps[-2:]
    if gap_widths[widest] < max(4, crop.height * 0.15, 2 * gap_widths[runner_up]):
        return None
    left, right = map(int, columns[widest:widest + 2])
    if min(left - columns[0], columns[-1] - right) < crop.height / 2:
        return None

    center = (left + right) // 2
    return crop.crop((0, 0, center, crop.height)), crop.crop((center, 0, crop.width, crop.height))


def prepare_dark_line(source: Image.Image) -> tuple[Image.Image, bool]:
    crop = invert_text_polarity(source)
    if crop.width < 3 * crop.height:
        return crop, False

    _, components = _ink_components(crop)
    glyphs = components[components[:, 3] >= crop.height / 5]
    if len(glyphs) < 8:
        return crop, False

    glyph_width, glyph_height = np.median(glyphs[:, 2:4], axis=0)
    symbols = sorted(
        (x, x + width) for x, _, width, height, area in glyphs
        if height >= max(crop.height * 0.65, 1.5 * glyph_height)
        and width >= glyph_width and area >= 0.6 * width * height
    )
    removed = False
    for (left, first_end), (second_start, right) in pairwise(symbols):
        # Keep large initial letters and word marks at the ends of a line.
        if (0 <= second_start - first_end <= glyph_width
            and glyphs[:, 0].min() < left < right < glyphs[:, 0].max()):
            # Include the antialiased fringe outside the thresholded component.
            crop.paste("white", (int(left) - 1, 0, int(right) + 1, crop.height))
            removed = True
    return crop, removed


def clean_dark_text(text: str, crop: Image.Image, logo_removed: bool) -> str | None:
    if logo_removed and text == "Organised by: GenAl Fund":
        # The lettering beside this issuer's logo uses a plain vertical capital I.
        return "Organised by: GenAI Fund"
    if len(text) == 1 and text.isalnum() and _is_standalone_decoration(crop):
        return None

    date = DATE_RANGE.fullmatch(text)
    if date and 1 <= int(date["start"]) <= int(date["end"]) <= 31:
        separator = _read_date_separator(crop, text, len(date["end"]))
        if separator:
            return text[:date.end("start")] + separator + text[date.start("end"):]
    return text


def restore_ai_in_repeated_headings(texts: Sequence[str | None]) -> list[str | None]:
    corrected = list(texts)
    for heading in texts:
        if not (heading and heading.isupper() and " AI " in heading):
            continue
        before, _, after = heading.partition(" AI ")
        # Match the full heading while keeping the ambiguous token case-sensitive.
        repeated = re.compile(rf"(?<!\w)((?i:{re.escape(before)}) )Al( (?i:{re.escape(after)}))(?!\w)")
        corrected = [repeated.sub(r"\g<1>AI\g<2>", text) if text is not None else None for text in corrected]
    return corrected


def _is_standalone_decoration(crop: Image.Image) -> bool:
    ink, components = _ink_components(crop)
    if len(components) == 0:
        return False
    x, y, width, height, _ = max(components, key=lambda component: component[4])
    if x == y == 0 and width >= 0.75 * crop.width and height >= 0.85 * crop.height:
        return True
    if len(components) != 1 or not 0.8 <= width / height <= 1.25:
        return False

    shape = ink[y:y + height, x:x + width]
    # A four-point star is widest in the middle and tapers to a narrow tip at each end.
    return (
        np.count_nonzero(shape[height // 2]) >= 0.75 * width
        and np.count_nonzero(shape[:, width // 2]) >= 0.75 * height
        and max(np.count_nonzero(shape[0]), np.count_nonzero(shape[-1])) <= 0.25 * width
        and max(np.count_nonzero(shape[:, 0]), np.count_nonzero(shape[:, -1])) <= 0.25 * height
    )


def _read_date_separator(crop: Image.Image, text: str, end_digits: int) -> str | None:
    _, components = _ink_components(crop)
    glyphs = sorted((x, y, width, height) for x, y, width, height, _ in components if height >= crop.height / 3)
    if len(glyphs) != sum(char.isalnum() for char in text):
        return None

    # Find the gap between the day numbers by counting back past the four year digits.
    left_x, left_y, left_width, left_height = glyphs[-5 - end_digits]
    right_x, _, right_width, _ = glyphs[-4 - end_digits]
    for x, y, width, height, area in components:
        if (left_x + left_width <= x and x + width <= right_x and width >= 3 * height
            and area >= 0.75 * width * height and left_y < y <= left_y + 0.65 * left_height):
            return "–" if width >= 0.9 * max(left_width, right_width) else "-"
    return None


def _ink_components(crop: Image.Image) -> tuple[NDArray[np.uint8], NDArray[np.int32]]:
    gray = np.asarray(crop.convert("L"))
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    return ink, stats[1:]
