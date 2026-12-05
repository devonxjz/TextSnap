from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from app.ocr.types import OcrLine, Polygon

Rect: TypeAlias = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class UiLayout:
    sidebar_right: int
    toolbar_bottom: int
    panels: tuple[Rect, ...]
    controls: tuple[Rect, ...]


def find_ui_layout(image: Image.Image) -> UiLayout | None:
    width, height = image.size
    if width < 360 or height < 200 or width < 1.2 * height:
        return None

    gray = np.asarray(image.convert("L"))
    left, right = width // 12, width // 3
    column_steps = np.abs(np.diff(gray[::max(1, height // 160), left:right].astype(np.int16), axis=1))
    divider = int(column_steps.mean(axis=0).argmax())
    if np.mean(column_steps[:, divider] >= 5) < 0.95:
        return None
    sidebar_right = left + divider + 1

    inset = sidebar_right + 6
    top_rows = gray[height // 50:height // 8, inset::max(1, (width - inset) // 160)].astype(np.int16)
    row_steps = np.abs(np.diff(top_rows, axis=0))
    separators = np.flatnonzero(np.mean(row_steps >= 5, axis=1) >= 0.95)
    if not len(separators):
        return None
    toolbar_bottom = height // 50 + int(separators[0]) + 1

    pane = image.crop((inset, toolbar_bottom, width, height))
    scaled = pane.copy()
    scaled.thumbnail((1600, 1600))
    rgb = np.asarray(scaled)
    pixels = rgb[::6, ::6].reshape(-1, 3)
    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    main_color = colors[counts.argmax()]
    if min(main_color) < 224 or counts.max() < 0.45 * len(pixels):
        return None

    differences = np.max(np.abs(rgb.astype(np.int16) - main_color), axis=2)
    scale_x, scale_y = pane.width / scaled.width, pane.height / scaled.height

    def to_rect(component: NDArray[np.int32]) -> Rect:
        x, y, w, h, _ = component
        return (inset + round(x * scale_x), toolbar_bottom + round(y * scale_y),
                inset + round((x + w) * scale_x), toolbar_bottom + round((y + h) * scale_y))

    panels = tuple(sorted((
        to_rect(component) for component in _regions(differences > 3)
        if component[2] >= scaled.width * 0.12 and component[3] >= scaled.height * 0.07
        and component[4] >= 0.65 * component[2] * component[3]
    ), key=lambda box: (box[1], box[0])))
    if len(panels) < 2:
        return None

    controls = []
    for component in _regions(differences > 5):
        _, _, w, h, area = component
        if 12 <= h * scale_y <= height * 0.075 and w >= 3.5 * h and area < 0.35 * w * h:
            rect = to_rect(component)
            if any(_inside(rect, panel) for panel in panels):
                controls.append(rect)
    return UiLayout(sidebar_right, toolbar_bottom, panels, tuple(controls))


def _regions(mask: NDArray[np.bool_]) -> NDArray[np.int32]:
    return cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]


def is_ui_icon(image: Image.Image, polygon: Polygon, layout: UiLayout) -> bool:
    left, top, right, bottom = _bounds(polygon)
    width, height = right - left, bottom - top
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    if top < layout.toolbar_bottom and layout.sidebar_right * 0.8 < center_x < layout.sidebar_right:
        if width <= layout.sidebar_right * 0.14 and height <= layout.toolbar_bottom * 0.75:
            ink = _tight_ink(image, left, top, right, bottom)
            if min(ink.shape) >= 6:
                vertical = np.count_nonzero(ink, axis=0) >= 0.65 * ink.shape[0]
                return np.count_nonzero(np.diff(np.r_[False, vertical, False])) >= 6
        return False

    if layout.sidebar_right * 0.8 < center_x < layout.sidebar_right and width <= layout.sidebar_right * 0.13:
        ink = _tight_ink(image, left, top, right, bottom, muted=True)
        if min(ink.shape) >= 6:
            rows = np.count_nonzero(ink, axis=1)
            height, width = ink.shape
            return rows[:height // 3].max() < 0.8 * width and rows[height // 2:].max() >= 0.8 * width
        return False

    for x1, y1, x2, y2 in layout.controls:
        control_height = y2 - y1
        if (y1 < center_y < y2 and x2 - control_height * 0.7 < center_x < x2
            and width <= control_height * 0.95 and height <= control_height * 0.85):
            return _looks_like_chevron(_tight_ink(image, left, top, right, bottom))

    if center_x > image.width * 0.93 and center_y > image.height * 0.92 and 0.75 <= width / max(1, height) <= 1.35:
        crop = image.crop((round(left), round(top), round(right), round(bottom)))
        rgb = np.asarray(crop).astype(np.int16)
        return np.mean(np.ptp(rgb, axis=-1) > 60) > 0.2
    return False


def _tight_ink(
    image: Image.Image, left: float, top: float, right: float, bottom: float, *, muted: bool = False,
) -> NDArray[np.uint8]:
    crop = image.crop((round(left), round(top), round(right), round(bottom)))
    gray = np.asarray(crop.convert("L"))
    if not gray.size or (muted and gray.min() < 175):
        return np.empty((0, 0), dtype=np.uint8)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ys, xs = np.nonzero(ink)
    return ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else np.empty((0, 0), dtype=np.uint8)


def _looks_like_chevron(ink: NDArray[np.uint8]) -> bool:
    if min(ink.shape) < 3:
        return False
    ys, xs = np.nonzero(ink)
    if not len(xs) or np.ptp(ys) > 0.85 * np.ptp(xs):
        return False
    parts = np.array_split(np.arange(xs.min(), xs.max() + 1), 3)
    if any(not np.isin(xs, part).any() for part in parts):
        return False
    left, middle, right = (float(np.mean(ys[np.isin(xs, part)])) for part in parts)
    return middle >= max(left, right) + 0.8 or middle <= min(left, right) - 0.8


def ui_blocks(lines: Sequence[OcrLine], layout: UiLayout) -> tuple[tuple[OcrLine, ...], ...]:
    groups: list[list[OcrLine]] = [[] for _ in range(4 + len(layout.panels))]
    for line in lines:
        left, top, right, bottom = _bounds(line.polygon)
        x, y = (left + right) / 2, (top + bottom) / 2
        if y < layout.toolbar_bottom:
            groups[0].append(line)
        elif x < layout.sidebar_right:
            groups[1].append(line)
        else:
            for index, panel in enumerate(layout.panels):
                if panel[0] <= x <= panel[2] and panel[1] <= y <= panel[3]:
                    groups[3 + index].append(line)
                    break
            else:
                groups[2 if y < layout.panels[0][1] else -1].append(line)
    return tuple(
        _panel_order(group, layout.controls) if 3 <= index < len(groups) - 1 else _row_order(group)
        for index, group in enumerate(groups) if group
    )


def _panel_order(lines: Sequence[OcrLine], controls: Sequence[Rect]) -> tuple[OcrLine, ...]:
    ordered = _row_order(lines)
    fields: dict[Rect, list[OcrLine]] = {}
    assignments: dict[OcrLine, Rect] = {}
    for line in ordered:
        left, top, right, bottom = _bounds(line.polygon)
        x, y = (left + right) / 2, (top + bottom) / 2
        for control in controls:
            x1, y1, x2, y2 = control
            if x1 <= x <= x2 and y1 - (y2 - y1) * 0.8 <= y <= y2:
                fields.setdefault(control, []).append(line)
                assignments[line] = control
                break

    arranged = []
    for line in ordered:
        control = assignments.get(line)
        if control is None:
            arranged.append(line)
        else:
            arranged.extend(fields.pop(control, ()))
    return tuple(arranged)


def _row_order(lines: Sequence[OcrLine]) -> tuple[OcrLine, ...]:
    rows: list[list[tuple[tuple[float, float, float, float], OcrLine]]] = []
    for bounds, line in sorted(((_bounds(line.polygon), line) for line in lines), key=lambda item: item[0][1]):
        if rows:
            _, top, _, bottom = rows[-1][0][0]
            overlap = min(bottom, bounds[3]) - max(top, bounds[1])
            if overlap >= 0.6 * min(bottom - top, bounds[3] - bounds[1]):
                rows[-1].append((bounds, line))
                continue
        rows.append([(bounds, line)])
    return tuple(line for row in rows for _, line in sorted(row, key=lambda item: item[0][0]))


def _bounds(polygon: Polygon) -> tuple[float, float, float, float]:
    xs, ys = zip(*polygon, strict=True)
    return min(xs), min(ys), max(xs), max(ys)


def _inside(inner: Rect, outer: Rect) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]
