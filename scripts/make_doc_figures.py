"""Tạo ảnh minh họa cho docs bằng cách chạy pipeline OCR thật trên ảnh mẫu của app.

Chạy từ thư mục gốc, cần trọng số trong weights/:
    python -m scripts.make_doc_figures docs/images
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from app.image_io import decode_image  # noqa: E402
from app.ocr.detection import detect_with_morphology, load_detector  # noqa: E402
from app.ocr.pipeline import _crop_line, run_ocr  # noqa: E402
from app.ocr.preprocess import gaussian_frequency_filter, resize_for_detection  # noqa: E402
from app.ocr.recognition import load_recognizer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "app/web/static/sample.jpg"
GREEN, BLUE, GRAY = "#15803d", "#2563eb", "#475569"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "font.family": "DejaVu Sans"})


class Recorder:
    """Bọc detector và recognizer để giữ lại đầu vào, đầu ra thật của từng bước."""

    def __init__(self, detect, recognize):
        self._detect, self._recognize = detect, recognize
        self.detector_inputs, self.detections, self.crops, self.texts = [], [], [], []

    def detect(self, image):
        boxes = self._detect(image)
        self.detector_inputs.append(image)
        self.detections.append(boxes)
        return boxes

    def recognize(self, crops):
        texts = self._recognize(crops)
        self.crops.append(list(crops))
        self.texts.append(list(texts))
        return texts

    def run(self, image):
        self.detector_inputs.clear(); self.detections.clear(); self.crops.clear(); self.texts.clear()
        return run_ocr(image, self.detect, self.recognize)


def gray(image):
    return np.asarray(image.convert("L"))


def show(ax, image, title):
    pixels = np.asarray(image)
    ax.imshow(pixels, cmap="gray" if pixels.ndim == 2 else None, vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")


def hist(ax, image, title, color=BLUE):
    counts = np.bincount(gray(image).ravel(), minlength=256)
    ax.bar(range(256), np.log10(1 + counts), width=1, color=color)
    ax.set_xlim(0, 255); ax.set_title(title)
    ax.set_xlabel("Mức xám"); ax.set_ylabel("log10(1 + số pixel)")


def draw_polygons(image, polygons, color=(21, 128, 61), width=3):
    canvas = image.convert("RGB").copy()
    pen = ImageDraw.Draw(canvas)
    for polygon in polygons:
        pen.line([*polygon, polygon[0]], fill=color, width=width)
    return canvas


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
    print("saved", path)


def text_panel(ax, lines, title):
    ax.axis("off"); ax.set_title(title)
    ax.text(0.02, 0.95, "\n".join(lines), va="top", fontsize=11, linespacing=1.6,
            transform=ax.transAxes, wrap=True)


def result_lines(result):
    return [line.text for line in result.lines]


def run_figure(rec, image, name, title, out):
    """Một hàng: ảnh vào, ảnh vào detector + khung, văn bản đọc được."""
    result = rec.run(image)
    working = rec.detector_inputs[0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    show(axes[0], image, title)
    show(axes[1], draw_polygons(working, rec.detections[0]),
         f"Vào detector ({working.width}×{working.height}), nhánh: {result.preprocessing.method}")
    warn = ", ".join(result.warnings) or "không có"
    text_panel(axes[2], result_lines(result) + ["", f"Cảnh báo: {warn}"],
               f"VietOCR đọc được ({len(result.lines)} dòng)")
    save(fig, out / name)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    steps, real = args.output / "steps", args.output / "real"
    steps.mkdir(parents=True, exist_ok=True); real.mkdir(parents=True, exist_ok=True)

    weights = ROOT / "weights"
    rec = Recorder(load_detector(weights / "PP-OCRv5_mobile_det", cpu_threads=2),
                   load_recognizer(weights / "vietocr/vgg_seq2seq.pth", cpu_threads=2))
    source = decode_image(SAMPLE.read_bytes())
    summary = {}

    # Toàn pipeline trên ảnh mẫu: các bước trung gian thật.
    result = rec.run(source)
    working, polygons_w = rec.detector_inputs[0], rec.detections[0]
    crops, texts = rec.crops[0], rec.texts[0]
    summary["sample"] = {"method": result.preprocessing.method, "lines": result_lines(result),
                         "warnings": list(result.warnings), "timings_ms": result.timings_ms.measured(),
                         "source_size": source.size, "working_size": working.size}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    show(axes[0], source, f"Ảnh gốc {source.width}×{source.height}")
    show(axes[1], gray(working), f"Ảnh làm việc {working.width}×{working.height} (mức xám)")
    hist(axes[2], working, f"Histogram → nhánh '{result.preprocessing.method}'")
    save(fig, steps / "b01_resize_gray_histogram.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    show(axes[0], draw_polygons(working, polygons_w), f"PP-OCRv5 Det: {len(polygons_w)} tứ giác trên ảnh làm việc")
    show(axes[1], draw_polygons(source, [l.polygon for l in result.lines], width=6),
         "Tứ giác quy đổi về ảnh nguồn (tọa độ trả trong JSON)")
    save(fig, steps / "b04_detection.png")

    finals = result_lines(result)
    fig, axes = plt.subplots(len(crops), 3, figsize=(14, 0.9 * len(crops) + 0.6),
                             gridspec_kw={"width_ratios": [1.3, 0.8, 0.8]})
    for row, (crop, text, final) in enumerate(zip(crops, texts, finals)):
        axes[row, 0].imshow(crop); axes[row, 0].axis("off")
        for col, value in ((1, text), (2, final)):
            axes[row, col].axis("off")
            axes[row, col].text(0, 0.5, value, va="center", fontsize=12,
                                color="#b91c1c" if col == 1 and value != final else "black")
    axes[0, 0].set_title("Dòng cắt và nắn từ ảnh nguồn (đầu vào VietOCR)")
    axes[0, 1].set_title("VietOCR, lượt đọc đầu")
    axes[0, 2].set_title("Sau khôi phục khoảng trắng, NFC")
    save(fig, steps / "b07_crops_recognition.png")

    # Ảnh tối mô phỏng → logarit, chạy OCR thật trên ảnh đã làm tối.
    dark = Image.fromarray((np.asarray(source) * 0.3).astype(np.uint8))
    dark_result = rec.run(dark)
    dark_working = rec.detector_inputs[0]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    show(axes[0, 0], gray(resize_for_detection(dark, 960)), "Ảnh mẫu làm tối ×0,3 (mô phỏng)")
    show(axes[0, 1], gray(dark_working), f"Đầu vào detector, nhánh: {dark_result.preprocessing.method}")
    hist(axes[1, 0], resize_for_detection(dark, 960), "Trước: dồn về vùng tối", GRAY)
    hist(axes[1, 1], dark_working, "Sau logarit: giãn mức thấp")
    save(fig, steps / "b02_log_transform.png")
    summary["dark"] = {"method": dark_result.preprocessing.method, "lines": result_lines(dark_result)}

    fig, ax = plt.subplots(figsize=(5, 4))
    levels = np.linspace(0, 1, 256)
    for alpha in (1, 4, 9, 30):
        ax.plot(levels * 255, 255 * np.log1p(alpha * levels) / np.log1p(alpha), label=f"α = {alpha}",
                lw=2.5 if alpha == 9 else 1.2)
    ax.plot([0, 255], [0, 255], "k--", lw=0.8, label="đồng nhất")
    ax.set_xlabel("Mức xám vào"); ax.set_ylabel("Mức xám ra"); ax.legend()
    ax.set_title("I' = ln(1+αI)/ln(1+α), app dùng α = 9")
    save(fig, steps / "b02b_log_curve.png")

    # Bóng đổ mô phỏng → Retinex.
    h, w = source.height, source.width
    yy, xx = np.mgrid[0:h, 0:w]
    shade = 0.25 + 0.75 * np.clip((xx / w) * 0.8 + (yy / h) * 0.6, 0, 1)
    shadow = Image.fromarray((np.asarray(source) * shade[..., None]).astype(np.uint8))
    shadow_result = rec.run(shadow)
    shadow_working = rec.detector_inputs[0]
    small = gray(resize_for_detection(shadow, 960)).astype(np.float32)
    background = gaussian_frequency_filter(small, max(1, min(small.shape) * 0.02)).clip(0, 255)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    show(axes[0], small, "Ảnh mẫu phủ bóng (mô phỏng)")
    show(axes[1], background, "Nền ước lượng: Gaussian trong miền FFT")
    show(axes[2], gray(shadow_working), f"Đầu vào detector, nhánh: {shadow_result.preprocessing.method}")
    save(fig, steps / "b03_retinex.png")
    summary["shadow"] = {"method": shadow_result.preprocessing.method, "lines": result_lines(shadow_result)}

    # Nền tối chữ sáng: dựng ảnh giao diện có chữ tiếng Việt rồi chạy OCR thật.
    font = ImageFont.truetype(_font(), 44)
    ui = Image.new("RGB", (1100, 360), (14, 17, 23))
    pen = ImageDraw.Draw(ui)
    for row, line in enumerate(("Phiếu giao nhận / Delivery note", "Người nhận: Nguyễn Văn An",
                                "Ghi chú: Giao tại sảnh A")):
        pen.text((50, 50 + row * 95), line, font=font, fill=(232, 236, 241))
    inv_result = run_figure(rec, ui, "b05_invert.png", "Ảnh giao diện nền tối (dựng bằng Pillow)", steps)
    summary["invert"] = {"method": inv_result.preprocessing.method, "lines": result_lines(inv_result)}

    # Đối chứng cổ điển: gọi đúng detect_with_morphology của app.
    morph = detect_with_morphology(working)
    _, ink = cv2.threshold(gray(working), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, round(working.width / 110) | 1), 1))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    show(axes[0], ink, "Ngưỡng Otsu (mực = trắng)")
    show(axes[1], cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel), "Đóng hình thái, phần tử ngang")
    show(axes[2], draw_polygons(working, [box.polygon for box in morph], (220, 38, 38), 2),
         f"detect_with_morphology: {len(morph)} khung (PP-OCR: {len(polygons_w)})")
    save(fig, steps / "b06_otsu_closing_baseline.png")
    summary["morphology_boxes"] = len(morph)

    # Kéo giãn tương phản trên dòng thật do detector tìm trong ảnh tối.
    dark_rec_line = rec.run(dark).lines[0]
    raw = _crop_line(np.asarray(dark), dark_rec_line.polygon)
    levels = gray(raw).astype(np.float32)
    low, high = np.percentile(levels, (1, 99))
    stretched = np.clip((levels - low) * 255 / (high - low), 0, 255).astype(np.uint8)
    fig, axes = plt.subplots(2, 2, figsize=(11, 4.8), gridspec_kw={"height_ratios": [1, 1.4]})
    show(axes[0, 0], gray(raw), f"Dòng cắt từ ảnh tối, dải p1–p99 = {high - low:.0f} < 128")
    show(axes[0, 1], stretched, "Sau kéo giãn p1 → 0, p99 → 255")
    hist(axes[1, 0], raw, "Trước", GRAY)
    hist(axes[1, 1], Image.fromarray(stretched), "Sau")
    save(fig, steps / "b08_contrast_stretch.png")

    diagrams = ROOT / "docs" / "diagrams"
    pipeline_diagram(diagrams / "pipeline-ocr.png", source, working, polygons_w, crops, result)
    dataflow_diagram(diagrams / "data-flow.png", source, working)
    sequence_diagram(diagrams / "sequence-ocr.png")

    (real / "figures_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# ---------- Sơ đồ ----------
INK, MUTED, LINE = "#14532d", "#475569", "#94a3b8"
FILL, OPT, ERR = "#ecfdf5", "#fff7ed", "#fef2f2"


def _canvas(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width * 10); ax.set_ylim(height * 10, 0); ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, title, body="", fill=FILL, edge=INK, dashed=False, size=11):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge,
                                lw=1.4, ls="--" if dashed else "-"))
    ax.text(x + 1.5, y + 2.2, title, fontsize=size, weight="bold", color=edge, va="top")
    if body:
        ax.text(x + 1.5, y + 5.6, body, fontsize=size - 2, color=MUTED, va="top", linespacing=1.45)


def _arrow(ax, start, end, color=INK, dashed=False, text="", text_offset=(0, -1.2)):
    ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                                ls="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if text:
        ax.text((start[0] + end[0]) / 2 + text_offset[0], (start[1] + end[1]) / 2 + text_offset[1], text,
                ha="center", fontsize=9, color=color)


def _thumb(ax, image, x, y, w, h):
    pixels = np.asarray(image)
    ih, iw = pixels.shape[:2]
    scale = min(w / iw, h / ih)
    dw, dh = iw * scale, ih * scale
    ox, oy = x + (w - dw) / 2, y + (h - dh) / 2
    ax.imshow(pixels, extent=(ox, ox + dw, oy + dh, oy), cmap="gray" if pixels.ndim == 2 else None,
              vmin=0, vmax=255, zorder=3)


def pipeline_diagram(path, source, working, polygons_w, crops, result):
    fig, ax = _canvas(16, 9.6)
    ax.text(2, 4.5, "TextSnap · Pipeline OCR (ảnh chụp từ một lần chạy thật trên ảnh mẫu của app)",
            fontsize=15, weight="bold", color=INK)
    w, h, gap = 32, 36, 7.3
    xs = [2 + i * (w + gap) for i in range(4)]
    top, bottom = 9, 54
    _box(ax, xs[0], top, w, h, "1. Giải mã ảnh", "image_io.py · JPEG/PNG ≤ 20 MiB, ≤ 25 MP\nxoay EXIF → ảnh nguồn")
    _thumb(ax, source, xs[0] + 2, top + 13, w - 4, h - 15)
    _box(ax, xs[1], top, w, h, "2. Tiền xử lý", "preprocess.py · resize cạnh dài ≤ 960 px\nhistogram chọn: gốc | log | retinex | invert")
    _thumb(ax, gray(working), xs[1] + 2, top + 13, w - 4, h - 15)
    _box(ax, xs[2], top, w, h, "3. Phát hiện dòng", "PP-OCRv5 Mobile Det trên ảnh làm việc\n→ tứ giác, quy đổi về ảnh nguồn")
    _thumb(ax, draw_polygons(working, polygons_w, width=4), xs[2] + 2, top + 13, w - 4, h - 15)
    _box(ax, xs[3], top, w, h, "Quét lại vùng nghi sót", "TEXTSNAP_RESCAN=on · mặc định TẮT\ntối đa 4 ô từ ảnh nguồn, gộp khung trùng",
         fill=OPT, edge="#c2410c", dashed=True)
    _box(ax, xs[0], bottom, w, h, "4. Cắt và nắn dòng", "warpPerspective từng tứ giác trên ẢNH NGUỒN\nkéo giãn p1–p99 nếu dải < 128 mức")
    for i, crop in enumerate(crops[:6]):
        _thumb(ax, crop, xs[0] + 4, bottom + 12.5 + i * 3.8, w - 8, 3.4)
    _box(ax, xs[1], bottom, w, h, "5. Nhận dạng", "VietOCR vgg_seq2seq · một mô hình\ncho cả tiếng Việt và tiếng Anh\npredict_batch theo chiều rộng dòng")
    ax.text(xs[1] + 2, bottom + 22, "\n".join(line.text for line in result.lines[:6]), fontsize=9, va="top",
            linespacing=1.4, bbox=dict(fc="white", ec=LINE))
    _box(ax, xs[2], bottom, w, h, "6. Hậu xử lý", "khôi phục khoảng trắng, sửa lỗi kiểm chứng\nchuẩn hóa NFC, ghép theo thứ tự đọc\ncảnh báo: blurred · glare · rotated · no text")
    t = result.timings_ms
    _box(ax, xs[3], bottom, w, h, "7. JSON trả về", "text, lines[{text, polygon}], image_size,\npreprocessing.method, warnings, timings_ms\n(+ preview, histograms nếu preview=true)")
    ax.text(xs[3] + 2, bottom + 22, f"Lần chạy này (i7-6500U, 2 luồng):\ntiền xử lý {t.preprocessing:.0f} ms\nphát hiện {t.detection:.0f} ms\n"
            f"nhận dạng {t.recognition:.0f} ms\ntổng {t.total:.0f} ms", fontsize=9, va="top", linespacing=1.4,
            bbox=dict(fc="white", ec=LINE))
    mid = top + h / 2
    _arrow(ax, (xs[0] + w, mid), (xs[1], mid)); _arrow(ax, (xs[1] + w, mid), (xs[2], mid))
    _arrow(ax, (xs[2] + w, mid), (xs[3], mid), color="#c2410c", dashed=True, text="tùy chọn")
    _arrow(ax, (xs[2] + w / 2, top + h), (xs[0] + w / 2, bottom), text="tứ giác (tọa độ ảnh nguồn)", text_offset=(0, -2))
    _arrow(ax, (xs[0] + w, bottom + h / 2), (xs[1], bottom + h / 2))
    _arrow(ax, (xs[1] + w, bottom + h / 2), (xs[2], bottom + h / 2))
    _arrow(ax, (xs[2] + w, bottom + h / 2), (xs[3], bottom + h / 2))
    ax.text(2, 94, "Không có bước chỉnh phối cảnh toàn trang: detector nhận ảnh đúng góc chụp; chỉ từng dòng được nắn khi cắt.",
            fontsize=10, color=MUTED, style="italic")
    save(fig, path)


def dataflow_diagram(path, source, working):
    fig, ax = _canvas(16, 5.8)
    ax.text(2, 4.5, "TextSnap · Luồng dữ liệu và hai hệ tọa độ", fontsize=15, weight="bold", color=INK)
    sw, ww = f"{source.width}×{source.height}", f"{working.width}×{working.height}"
    items = [
        ("Tệp upload", "multipart 'file'\nJPEG / PNG\nkiểm tra byte, pixel"),
        ("Ảnh nguồn RGB", f"sau xoay EXIF\nví dụ {sw}\n= hệ tọa độ trả về"),
        ("Ảnh làm việc", f"cạnh dài ≤ 960 px\nví dụ {ww}\n+ nhánh tăng cường"),
        ("Tứ giác", "4 đỉnh [x, y]\ntrên ảnh làm việc\n→ nhân tỉ lệ về nguồn"),
        ("Ảnh dòng", "cắt từ ảnh nguồn\nnắn thẳng, chừa viền\nkéo giãn tương phản"),
        ("Chuỗi ký tự", "VietOCR theo lô\nkhôi phục khoảng trắng\nNFC"),
        ("JSON", "text, lines, image_size\npreprocessing, warnings\ntimings_ms"),
    ]
    w, gap, y, h = 19.5, 3.2, 10, 24
    for i, (title, body) in enumerate(items):
        x = 2 + i * (w + gap)
        fill = "#eff6ff" if title in ("Ảnh làm việc", "Tứ giác") else FILL
        _box(ax, x, y, w, h, title, body, fill=fill)
        if i:
            _arrow(ax, (x - gap, y + h / 2), (x, y + h / 2))
    _thumb(ax, source, 2 + 1 * (w + gap) + 1.5, y + 13, w - 3, 10)
    _thumb(ax, gray(working), 2 + 2 * (w + gap) + 1.5, y + 13, w - 3, 10)
    x_src, x_line = 2 + 1 * (w + gap) + w / 2, 2 + 4 * (w + gap) + w / 2
    ax.annotate("", (x_line, y + h), (x_src, y + h + 1), arrowprops=dict(arrowstyle="-|>", color="#c2410c", lw=1.4,
                ls="--", connectionstyle="arc3,rad=0.25", shrinkA=0, shrinkB=0))
    ax.text((x_src + x_line) / 2, 46, "ảnh nguồn giữ trong bộ nhớ để cắt dòng ở độ phân giải đầy đủ",
            ha="center", fontsize=10, color="#c2410c")
    ax.text(2, 54, "Xanh dương: hệ tọa độ ảnh làm việc (chỉ dùng nội bộ).  Xanh lá: hệ tọa độ ảnh nguồn (trả cho web để vẽ khung).",
            fontsize=10, color=MUTED, style="italic")
    save(fig, path)


def sequence_diagram(path):
    fig, ax = _canvas(14, 10.4)
    ax.text(2, 4.5, "TextSnap · Sơ đồ tuần tự POST /ocr (theo app/api.py)", fontsize=15, weight="bold", color=INK)
    lanes = {"web": 18, "api": 62, "worker": 112}
    names = {"web": ("Trình duyệt", "app/web/static/app.js"), "api": ("FastAPI", "handle_ocr · vòng lặp sự kiện"),
             "worker": ("Worker CPU", "_process_image · 1 luồng riêng")}
    for key, x in lanes.items():
        _box(ax, x - 15, 8, 30, 8, *names[key], size=10)
        ax.plot([x, x], [16, 100], color=LINE, ls="--", lw=1)

    def msg(a, b, y, text, color=INK, dashed=False):
        _arrow(ax, (lanes[a], y), (lanes[b], y), color=color, dashed=dashed, text=text)

    def note(x, y, w, h, text, fill=FILL):
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=LINE, lw=1, zorder=2))
        ax.text(x + 1, y + 1.2, text, fontsize=9, va="top", color=MUTED, linespacing=1.4, zorder=3)

    msg("web", "api", 22, "POST /ocr  multipart: file, preview")
    note(lanes["api"] + 2, 25, 34, 6, "1. admission: còn chỗ? (1 chạy + 2 chờ)", OPT)
    msg("api", "web", 34, "503 ocr_busy + Retry-After: 1", "#b91c1c", True)
    note(lanes["api"] + 2, 37, 34, 7, "2. _read_upload: content-type, kích thước\n   multipart ≤ 20 MiB + 64 KiB, trường file/preview", OPT)
    msg("api", "web", 47, "400 / 413 / 415 / 422", "#b91c1c", True)
    note(lanes["api"] + 2, 50, 34, 5, "3. chờ khóa inference → đo queue_wait")
    msg("api", "worker", 59, "run_in_executor(bytes, preview)")
    note(lanes["worker"] - 14, 62, 33, 9, "4. decode_image: JPEG/PNG thật,\n   ≤ 25 MP, xoay EXIF, PNG → nền trắng")
    msg("worker", "api", 74, "ImageDecodeError → 400 / 413 / 415", "#b91c1c", True)
    note(lanes["worker"] - 14, 77, 33, 11, "5. run_ocr: tiền xử lý → PP-OCRv5 Det\n   → cắt dòng → VietOCR → NFC\n   (+ preview, histogram nếu bật)")
    msg("worker", "api", 92, "OcrResponse", dashed=True)
    msg("api", "web", 97, "200 JSON, kể cả khi không có chữ (warnings)", dashed=True)
    ax.text(lanes["web"] - 15, 103, "Web vẽ polygon theo image_size và hiển thị văn bản; lỗi thì giữ ảnh để thử lại.",
            fontsize=9, color=MUTED)
    save(fig, path)

def _font():
    for path in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/Library/Fonts/Arial Unicode.ttf"):
        if Path(path).is_file():
            return path
    sys.exit("Cần một font có dấu tiếng Việt.")


if __name__ == "__main__":
    main()
