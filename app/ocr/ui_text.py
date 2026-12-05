from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from app.ocr.preprocess import sharpen_for_ocr
from app.ocr.types import Polygon
from app.ocr.ui_layout import UiLayout

UI_LABELS = {
    "Bảng điểu khiển": "Bảng điều khiển",
    "Bắt đấu chơi": "Bắt đầu chơi",
    "Đăng kỳ": "Đăng ký",
    "Luyện đế Cambridge": "Luyện đề Cambridge",
    "Luyện để Cambridge": "Luyện đề Cambridge",
    "Chuỗi O ngày": "Chuỗi 0 ngày",
    "Tổng XP O": "Tổng XP 0",
    "Trợ lý luyện ielts": "Trợ lý luyện IELTS",
    "Tutoral": "TutorAI",
    "Góp ý cho Tutoral": "Góp ý cho TutorAI",
    "MỆO NHỎ": "MẸO NHỎ",
}


def prepare_ui_crops(
    crops: Sequence[Image.Image], polygons: Sequence[Polygon], layout: UiLayout, image_size: tuple[int, int],
) -> list[Image.Image]:
    prefixes = [_prefix_gap(crop) for crop in crops]
    positions = [tuple(map(min, zip(*polygon, strict=True))) for polygon in polygons]
    starts = [
        _source_start(crop, left, prefix[1])
        for crop, (left, top), prefix in zip(crops, positions, prefixes, strict=True)
        if prefix and left < layout.sidebar_right and layout.toolbar_bottom <= top < image_size[1] * 0.8
    ]

    prepared = []
    for crop, (left, top), prefix in zip(crops, positions, prefixes, strict=True):
        toolbar = left >= layout.sidebar_right and top < layout.toolbar_bottom
        if prefix:
            first_end, next_start = prefix
            start = _source_start(crop, left, next_start)
            sidebar_icon = (left < layout.sidebar_right and layout.toolbar_bottom <= top < image_size[1] * 0.8
                            and next_start - first_end >= 7
                            and sum(abs(other - start) <= 4 for other in starts) >= 3)
            toolbar_icon = toolbar and next_start - first_end >= 6
            badge_icon = (left > image_size[0] * 0.7 and layout.toolbar_bottom <= top < layout.panels[0][1]
                          and _has_color(crop.crop((0, 0, first_end, crop.height)), minimum=0.035))
            navigation_icon = (abs(left - layout.panels[0][0]) < crop.height / 2
                               and layout.toolbar_bottom <= top < layout.panels[0][1]
                               and np.count_nonzero(_ink_mask(crop)[:, :first_end].any(axis=1)) <= crop.height * 0.2)
            if sidebar_icon or toolbar_icon or badge_icon or navigation_icon:
                crop = crop.crop((max(0, next_start - 3), 0, crop.width, crop.height))

        long_note = left >= layout.sidebar_right and crop.width >= crop.height * 12
        sidebar_note = left < layout.sidebar_right and top > image_size[1] * 0.85 and crop.width >= crop.height * 7.5
        if toolbar or long_note or sidebar_note or _has_color(crop, minimum=0.6):
            crop = _tighten(crop)
        prepared.append(crop)
    return prepared


def clean_ui_text(text: str, crop: Image.Image) -> str:
    label = UI_LABELS.get(text)
    if label is not None:
        return label
    if text.startswith(("Chủ để:", "Chủ đế:")):
        text = "Chủ đề:" + text[len("Chủ đề:"):]
    text = text.replace("máy chù tính lại", "máy chủ tính lại").replace(
        "(thường thời gian, phạt lượt)", "(thưởng thời gian, phạt lượt)",
    ).replace("cùng Al7 So sánh", "cùng AI? So sánh")
    if text and (text[-1].isalpha() or text.endswith(")")):
        text += _read_ui_ending(crop, closes_parenthesis=text.endswith(")"))
    return text


def _read_ui_ending(crop: Image.Image, *, closes_parenthesis: bool) -> str:
    right_edge = crop.crop((max(0, crop.width - 2 * crop.height), 0, crop.width, crop.height))
    ink = _ink_mask(sharpen_for_ocr(right_edge.convert("L")))
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    components = sorted(
        (x, y, w, h) for x, y, w, h, _ in stats if y > 0 and y + h < crop.height
    )
    if len(components) < 2:
        return ""

    (stroke_x, stroke_y, stroke_width, stroke_height), (dot_x, dot_y, dot_width, dot_height) = components[-2:]
    if stroke_height < 6 or max(dot_width, dot_height) > stroke_height * 0.3 or stroke_width > stroke_height * 0.5:
        return ""
    horizontal_gap = dot_x - (stroke_x + stroke_width)
    stroke_bottom = stroke_y + stroke_height
    if closes_parenthesis:
        if 1 <= horizontal_gap <= stroke_height * 0.4 and stroke_y + 0.6 * stroke_height <= dot_y < stroke_bottom:
            return "."
        return ""

    # An exclamation point has a detached dot below a narrow stroke at the baseline.
    if horizontal_gap >= 0 or not 1 <= dot_y - stroke_bottom <= stroke_height * 0.4:
        return ""
    baseline = dot_y + dot_height
    return "!" if any(
        0 <= stroke_x - (x + width) <= stroke_height * 0.75
        and height >= stroke_height * 0.6 and abs(baseline - (y + height)) <= 2
        for x, y, width, height in components[:-2]
    ) else ""


def _prefix_gap(crop: Image.Image) -> tuple[int, int] | None:
    if crop.width < crop.height * 2:
        return None
    active = np.count_nonzero(_ink_mask(crop), axis=0) > 1
    boundaries = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    runs: list[tuple[int, int]] = []
    for start, end in boundaries:
        if runs and start - runs[-1][1] <= 2:
            runs[-1] = (runs[-1][0], int(end))
        else:
            runs.append((int(start), int(end)))
    if len(runs) < 2:
        return None
    first, second = runs[:2]
    if first[1] - first[0] > min(24, crop.height * 0.7) or second[0] - first[1] < max(4, crop.height * 0.15):
        return None
    return first[1], second[0]


def _source_start(crop: Image.Image, left: float, start: int) -> float:
    return left + start - max(2, round(crop.height * 0.065))


def _has_color(crop: Image.Image, *, minimum: float) -> bool:
    return bool(np.mean(np.ptp(np.asarray(crop).astype(np.int16), axis=-1) > 45) >= minimum)


def _tighten(crop: Image.Image) -> Image.Image:
    ys, xs = np.nonzero(_ink_mask(crop))
    if not len(xs):
        return crop
    return crop.crop((max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2),
                      min(crop.width, int(xs.max()) + 3), min(crop.height, int(ys.max()) + 3)))


def _ink_mask(crop: Image.Image) -> NDArray[np.uint8]:
    gray = np.asarray(crop.convert("L"))
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
