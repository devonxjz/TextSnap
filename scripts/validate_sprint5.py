"""Run the CPU configuration comparison on the labeled development pages."""

import json
import os
from argparse import ArgumentParser
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from sys import stderr
from contextlib import redirect_stdout
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageFilter

from app.image_io import decode_image
from app.ocr.detection import load_detector
from app.ocr.pipeline import _crop_line, run_ocr
from app.ocr.recognition import load_recognizer
from app.ocr.types import Polygon, RescanMode
from scripts.benchmark_ocr import PageScore, Sample, _latency, _quality, load_samples, score_page

DEVELOPMENT_PAGES = {"01.png", "04.png", "07.png"}
HELD_OUT_PAGES = {"02.png", "05.png", "08.png", "10.png"}
CONFIGURATIONS: tuple[tuple[int, RescanMode], ...] = (
    (960, "off"), (1280, "off"), (1600, "off"), (960, "on"),
)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--examples", type=Path, help="Write failure examples and a held-out manifest to a new directory.")
    options.add_argument("--recognition-study", action="store_true", help="Compare 1, 2 and 4 threads on labeled crops.")
    args = parser.parse_args()
    manifest = Path("data/sprint1_baseline/manifest.json")
    samples = load_samples(manifest)
    if args.examples:
        _write_examples(samples, args.examples)
        return
    if args.recognition_study:
        _run_recognition_study([sample for sample in samples if sample.image.name in DEVELOPMENT_PAGES])
        return
    cases = [case for sample in samples if sample.image.name in DEVELOPMENT_PAGES for case in _cases(sample)]
    assert len(cases) == 9
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    cv2.setNumThreads(2)
    with redirect_stdout(stderr):
        detect = load_detector(Path("weights/PP-OCRv5_mobile_det"), cpu_threads=2)
        recognize = load_recognizer(Path("weights/vietocr/vgg_seq2seq.pth"), cpu_threads=2)
        run_ocr(cases[0][0], detect, recognize)
        runs = []
        for index, (image, sample) in enumerate(cases):
            settings = CONFIGURATIONS if index % 2 == 0 else CONFIGURATIONS[::-1]
            for side, rescan in settings:
                result = run_ocr(image, detect, recognize, detector_max_side=side, rescan=rescan)
                score = score_page(result.text, [line.polygon for line in result.lines], sample)
                runs.append({
                    "page": sample.image.name, "language": sample.language, "condition": sample.condition,
                    "detector_side": side, "rescan": rescan, "method": result.preprocessing.method,
                    "timings_ms": result.timings_ms.measured(), "score": asdict(score),
                })
            print(f"Measured {sample.image.name} {sample.condition}", file=stderr, flush=True)

        reference_crops = [
            {"page": sample.image.name, "language": sample.language, "condition": sample.condition,
             "score": asdict(_score_reference_crops(image, sample, recognize))}
            for image, sample in cases if sample.condition == "small_dark_blur"
        ]

    for row in runs:
        assert row["score"]["reference_lines"] > 0
    summaries = []
    for side, rescan in CONFIGURATIONS:
        config_rows = [row for row in runs if (row["detector_side"], row["rescan"]) == (side, rescan)]
        for condition in ("all", "clear", "small", "small_dark_blur"):
            rows = [row for row in config_rows if condition == "all" or row["condition"] == condition]
            stages = sorted({stage for row in rows for stage in row["timings_ms"]})
            summaries.append({
                "detector_side": side, "rescan": rescan, "condition": condition, "pages": len(rows),
                "rescanned": sum("rescan" in row["timings_ms"] for row in rows),
                "methods": dict(Counter(row["method"] for row in rows)),
                "quality": _quality([row["score"] for row in rows]),
                "timings_ms": {stage: _latency([
                    row["timings_ms"][stage] for row in rows if stage in row["timings_ms"]
                ]) for stage in stages},
            })
    print(json.dumps({"cpu_threads": 2, "summary": summaries, "reference_crops": reference_crops, "results": runs},
                     ensure_ascii=False, indent=2))


def _cases(sample: Sample) -> list[tuple[Image.Image, Sample]]:
    image = decode_image(sample.image.read_bytes())
    page = Image.new("RGB", (image.width * 2, image.height * 2), "white")
    left, top = image.width // 5, image.height // 5
    page.paste(image, (left, top))
    shifted = tuple(_offset(box, left, top) for box in sample.polygons)
    small = replace(sample, condition="small", polygons=shifted)
    hard = page.filter(ImageFilter.GaussianBlur(2)).point([round(level * 0.28) for level in range(256)] * 3)
    return [(image, replace(sample, condition="clear")), (page, small),
            (hard, replace(small, condition="small_dark_blur"))]


def _offset(box: Polygon, left: int, top: int) -> Polygon:
    first, second, third, fourth = ((x + left, y + top) for x, y in box)
    return first, second, third, fourth


def _turn(box: Polygon, angle: int, size: tuple[int, int]) -> Polygon:
    """Map a label polygon the way Image.rotate(angle, expand=True) turns its pixels."""
    width, height = size
    if angle == 90:
        return tuple((y, width - 1 - x) for x, y in box)
    if angle == 180:
        return tuple((width - 1 - x, height - 1 - y) for x, y in box)
    return tuple((height - 1 - y, x) for x, y in box)


def _score_reference_crops(
    image: Image.Image, sample: Sample, recognize: Callable[[Sequence[Image.Image]], Sequence[str]],
) -> PageScore:
    pixels = np.asarray(image)
    crops = [_crop_line(pixels, box) for box in sample.polygons]
    return score_page("\n".join(recognize(crops)), sample.polygons, sample)


def _write_examples(samples: Sequence[Sample], directory: Path) -> None:
    page = next(sample for sample in samples if sample.image.name == "07.png")
    source = decode_image(page.image.read_bytes())
    hard, hard_sample = _cases(page)[-1]
    glare = source.copy()
    glare.paste("white", (0, 0, source.width // 2, source.height * 2 // 3))
    missing = source.copy()
    cropped_at = max(0, int(min(y for _, y in page.polygons[-2])) - 2)
    missing.paste("white", (0, cropped_at, source.width, source.height))
    examples = [
        ("small-dark-blur.png", hard, hard_sample),
        ("severe-blur.png", source.filter(ImageFilter.GaussianBlur(12)), replace(page, condition="severe_blur")),
        ("glare.png", glare, replace(page, condition="simulated_glare")),
        ("glare-soft.png", _soft_glare(source), replace(page, condition="soft_glare")),
        ("missing.png", missing, replace(page, condition="occluded_page")),
        ("blank.png", Image.new("RGB", source.size, "white"), Sample(Path("blank.png"), condition="blank")),
    ]
    examples += [
        (f"rotated-{angle}.png", source.rotate(angle, expand=True),
         replace(page, condition=f"rotated_{angle}", polygons=tuple(
             _turn(box, angle, source.size) for box in page.polygons)))
        for angle in (90, 180, 270)
    ]
    directory.mkdir(parents=True)
    for name, image, _ in examples:
        image.save(directory / name)
    cases = [dict(asdict(sample), image=name) for name, _, sample in examples]
    heldout = [dict(asdict(sample), image=str(sample.image.resolve())) for sample in samples
               if sample.image.name in HELD_OUT_PAGES]
    for name, rows in (("failure_cases.json", cases), ("heldout.json", heldout)):
        (directory / name).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def _soft_glare(image: Image.Image, center=(400, 300), radius=420) -> Image.Image:
    """Grey paper with a clipped highlight, closer to a lamp reflection than a flat white block."""
    paper = np.asarray(Image.eval(image.convert("L"), lambda level: int(level * 0.84) + 1)).astype(np.float32)
    y, x = np.mgrid[:paper.shape[0], :paper.shape[1]]
    falloff = np.clip(1 - np.hypot(x - center[0], y - center[1]) / radius, 0, 1) ** 1.5
    return Image.fromarray(np.clip(paper + 255 * falloff, 0, 255).astype(np.uint8)).convert("RGB")


def _run_recognition_study(samples: Sequence[Sample]) -> None:
    import torch
    from vietocr.tool.config import Cfg
    from vietocr.tool.translate import resize

    weights = Path("weights/vietocr")
    config = Cfg.load_config_from_file(weights / "base.yml")
    config.update(Cfg.load_config_from_file(weights / "vgg-seq2seq.yml"))
    settings = config["dataset"]
    recognize = load_recognizer(weights / "vgg_seq2seq.pth", cpu_threads=2)
    report = []
    for sample in samples:
        pixels = np.asarray(decode_image(sample.image.read_bytes()))
        crops = [_crop_line(pixels, box) for box in sample.polygons]
        widths = {
            resize(crop.width, crop.height, settings["image_height"],
                   settings["image_min_width"], settings["image_max_width"])[0]
            for crop in crops
        }
        for threads in (1, 2, 4):
            torch.set_num_threads(threads)
            recognize(crops)
            durations = []
            for _ in range(3):
                start = perf_counter()
                recognized = recognize(crops)
                durations.append((perf_counter() - start) * 1000)
            report.append({
                "page": sample.image.name, "language": sample.language, "threads": threads,
                "lines": len(crops), "width_buckets": len(widths),
                "reference_line_lengths": [len(text) for text in sample.text.splitlines()],
                "timings_ms": _latency(durations),
                "score": asdict(score_page("\n".join(recognized), sample.polygons, sample)),
            })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
