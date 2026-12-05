import argparse
import json
import os
import platform
from collections import Counter
from collections.abc import Sequence
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from hashlib import file_digest
from importlib.metadata import version
from itertools import batched, islice
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from sys import stderr
from time import perf_counter

import cv2
import numpy as np

from app.image_io import DEFAULT_MAX_BYTES, decode_image
from app.ocr.detection import load_detector
from app.ocr.pipeline import DEFAULT_CPU_THREADS, DEFAULT_DETECTOR_MAX_SIDE, DEFAULT_RESCAN, run_ocr
from app.ocr.recognition import load_recognizer
from app.ocr.types import Polygon
from scripts.icdar import iter_recognition_crops, iter_scene_samples, score_scene
from scripts.metrics import edit_distance as _edit_distance, scoring_text as _scoring_text


@dataclass(frozen=True, slots=True)
class Sample:
    image: Path
    language: str = "unknown"
    condition: str = "unknown"
    text: str = ""
    polygons: tuple[Polygon, ...] = ()


@dataclass(frozen=True, slots=True)
class PageScore:
    edits: int
    reference_characters: int
    matches: int
    predicted_lines: int
    reference_lines: int


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure TextSnap OCR on CPU after warm-up.")
    parser.add_argument("images", type=Path, nargs="*")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--icdar-images", type=Path, help="ICDAR image ZIP or local JPEG directory.")
    parser.add_argument("--icdar-labels", type=Path, help="ICDAR Task 1 label ZIP.")
    parser.add_argument("--icdar-crops", type=Path, help="Pinned ICDAR recognition Parquet.")
    parser.add_argument("--detector-dir", type=Path, default=Path("weights/PP-OCRv5_mobile_det"))
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/vietocr/vgg_seq2seq.pth"))
    parser.add_argument("--detector-side", type=int, default=DEFAULT_DETECTOR_MAX_SIDE)
    parser.add_argument("--threads", type=int, default=DEFAULT_CPU_THREADS)
    parser.add_argument("--rescan", choices=("off", "on", "sharpen"), default=DEFAULT_RESCAN)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Cap the number of images for a smoke run.")
    args = parser.parse_args()
    if sum(map(bool, (args.images, args.manifest, args.icdar_images, args.icdar_crops))) != 1:
        parser.error("Select image paths, --manifest, --icdar-images, or --icdar-crops.")
    if bool(args.icdar_images) != bool(args.icdar_labels):
        parser.error("Use --icdar-images and --icdar-labels together.")
    if min(args.threads, args.detector_side, args.repeats) < 1:
        parser.error("Thread count, detector side and repeats must be positive.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if (args.icdar_images or args.icdar_crops) and args.repeats != 1:
        parser.error("ICDAR modes score each example once. Run the benchmark again for new timings.")

    cv2.setNumThreads(args.threads)
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    with redirect_stdout(stderr):
        loaded_at = perf_counter()
        detect = None if args.icdar_crops else load_detector(args.detector_dir, cpu_threads=args.threads)
        recognize = load_recognizer(args.checkpoint, cpu_threads=args.threads)
        model_load_ms = (perf_counter() - loaded_at) * 1000

        if args.icdar_crops:
            measured = _benchmark_crops(args, recognize)
        elif args.icdar_images:
            measured = _benchmark_scene(args, detect, recognize)
        else:
            measured = _benchmark_documents(args, detect, recognize)

    print(json.dumps({
        "device": "cpu",
        "cpu_model": _cpu_model(),
        "platform": platform.machine(),
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in ("paddleocr", "paddlepaddle", "torch", "vietocr")},
        "detector_model_dir": str(args.detector_dir) if detect is not None else None,
        "recognizer_checkpoint": str(args.checkpoint),
        "detector_max_side": args.detector_side,
        "cpu_threads": args.threads,
        "concurrent_inferences": 1,
        "rescan": args.rescan,
        "model_load_ms": model_load_ms,
        "repeats": args.repeats,
        **measured,
    }, ensure_ascii=False, indent=2))


def _benchmark_documents(args, detect, recognize) -> dict:
    samples = load_samples(args.manifest) if args.manifest else [Sample(path) for path in args.images]
    samples = samples[:args.limit]
    rows = []
    for index, sample in enumerate(samples):
        started = perf_counter()
        with sample.image.open("rb") as image_file:
            encoded = image_file.read(DEFAULT_MAX_BYTES + 1)
        loaded = perf_counter()
        source = decode_image(encoded)
        decode_ms = (perf_counter() - loaded) * 1000
        if index == 0:
            run_ocr(source, detect, recognize, detector_max_side=args.detector_side, rescan=args.rescan)
        for _ in range(args.repeats):
            result = run_ocr(source, detect, recognize, detector_max_side=args.detector_side, rescan=args.rescan)
            polygons = [line.polygon for line in result.lines]
            score = asdict(score_page(result.text, polygons, sample)) if args.manifest else None
            rows.append({
                "image": str(sample.image), "language": sample.language, "condition": sample.condition,
                "text": result.text, "lines": [asdict(line) for line in result.lines], "image_size": result.image_size,
                "preprocessing": asdict(result.preprocessing), "warnings": result.warnings,
                "timings_ms": {"load": (loaded - started) * 1000, "decode": decode_ms, **result.timings_ms.measured()},
                "score": score,
                "line_cer": _score_document_lines(result.lines, sample) if score is not None else None,
            })

    groups = {}
    for key in ("language", "condition"):
        groups[key] = {
            value: _document_quality([row for row in rows if row[key] == value])
            for value in sorted({row[key] for row in rows})
        }
    return {"mode": "documents", "sample_count": len(samples), "timings_ms": _timings(rows),
            "quality": _document_quality(rows), "groups": groups, "results": rows}


def _benchmark_scene(args, detect, recognize) -> dict:
    rows = []
    started = perf_counter()
    for index, sample in enumerate(islice(iter_scene_samples(args.icdar_images, args.icdar_labels), args.limit)):
        loaded = perf_counter()
        source = decode_image(sample.image)
        decode_ms = (perf_counter() - loaded) * 1000
        if index == 0:
            run_ocr(source, detect, recognize, detector_max_side=args.detector_side, rescan=args.rescan)
        result = run_ocr(source, detect, recognize, detector_max_side=args.detector_side, rescan=args.rescan)
        rows.append({"image": sample.name, "score": asdict(score_scene(result.lines, sample.words)),
                     "timings_ms": {"load": (loaded - started) * 1000, "decode": decode_ms, **result.timings_ms.measured()}})
        if len(rows) % 25 == 0:
            print(f"ICDAR scene: {len(rows)} images", file=stderr, flush=True)
        started = perf_counter()

    totals = _score_totals(rows)
    return {"mode": "icdar_scene", "dataset": str(args.icdar_images), "labels": str(args.icdar_labels),
            "labels_sha256": _sha256(args.icdar_labels),
            "images_sha256": _sha256(args.icdar_images) if args.icdar_images.is_file() else None,
            "sample_count": len(rows), "timings_ms": _timings(rows),
            "detection": _word_metrics(totals, "detection_matches"),
            "end_to_end": _word_metrics(totals, "end_to_end_matches"),
            "cer": _ratio(totals["edits"], totals["reference_characters"]),
            "score_totals": totals, "results": rows}


def _benchmark_crops(args, recognize) -> dict:
    rows = []
    batches = []
    started = perf_counter()
    for batch in batched(islice(iter_recognition_crops(args.icdar_crops), args.limit), 32):
        images, labels = zip(*batch, strict=True)
        load_ms = (perf_counter() - started) * 1000
        if not rows:
            recognize(images)
        started = perf_counter()
        predictions = recognize(images)
        elapsed = (perf_counter() - started) * 1000
        batches.append({"load_decode_ms": load_ms, "recognition_ms": elapsed, "size": len(batch)})
        for expected, actual in zip(labels, predictions, strict=True):
            expected, actual = _scoring_text(expected), _scoring_text(actual)
            rows.append({"edits": _edit_distance(expected, actual), "reference_characters": len(expected),
                         "exact": expected == actual, "case_insensitive_exact": expected.casefold() == actual.casefold()})
        if len(rows) % 256 == 0:
            print(f"ICDAR recognition: {len(rows)} crops", file=stderr, flush=True)
        started = perf_counter()
    if not rows:
        raise ValueError("The recognition split has no crops.")
    return {"mode": "icdar_crops", "dataset": str(args.icdar_crops), "dataset_sha256": _sha256(args.icdar_crops),
            "sample_count": len(rows), "batch_size": 32,
            "quality": {"cer": _ratio(sum(row["edits"] for row in rows), sum(row["reference_characters"] for row in rows)),
                        "exact_accuracy": _ratio(sum(row["exact"] for row in rows), len(rows)),
                        "case_insensitive_accuracy": _ratio(sum(row["case_insensitive_exact"] for row in rows), len(rows))},
            "timings_ms": {"batch": _latency([row["recognition_ms"] for row in batches]),
                           "amortized_crop": _latency([row["recognition_ms"] / row["size"] for row in batches]),
                           "load_decode": _latency([row["load_decode_ms"] for row in batches])},
            "batches": batches, "results": rows}


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def _timings(rows: Sequence[dict]) -> dict:
    stages = {stage for row in rows for stage in row["timings_ms"]}
    return {stage: _latency([row["timings_ms"][stage] for row in rows if stage in row["timings_ms"]])
            for stage in sorted(stages)}


def _score_totals(rows: Sequence[dict]) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for row in rows:
        totals.update(row["score"])
    return dict(totals)


def _word_metrics(totals: dict[str, int], name: str) -> dict:
    matches, predicted, reference = totals[name], totals["predicted_words"], totals["reference_words"]
    return {"precision": _ratio(matches, predicted), "recall": _ratio(matches, reference),
            "f1": _ratio(2 * matches, predicted + reference)}


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _document_quality(rows: Sequence[dict]) -> dict | None:
    scores = [row["score"] for row in rows if row["score"] is not None]
    if not scores:
        return None
    quality = _quality(scores)
    lines = [row["line_cer"] for row in rows if row["line_cer"] is not None]
    quality["line_cer"] = _ratio(sum(row[0] for row in lines), sum(row[1] for row in lines))
    quality["blank_images"] = sum(row["reference_lines"] == 0 for row in scores)
    quality["blank_false_positives"] = sum(row["reference_lines"] == 0 and row["predicted_lines"] > 0 for row in scores)
    return quality


def load_samples(manifest: Path) -> list[Sample]:
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("The manifest must contain a nonempty list of samples.")

    samples = []
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(field), str) for field in ("image", "language", "text")
        ):
            raise ValueError("Each sample needs image, language and text strings.")
        if not isinstance(row.get("polygons"), list):
            raise ValueError("Each sample needs a list of reference polygons.")
        condition = row.get("condition", "unknown")
        if not isinstance(condition, str):
            raise ValueError("Image condition must be a string.")
        samples.append(Sample(
            image=manifest.parent / row["image"],
            language=row["language"],
            condition=condition,
            text=row["text"],
            polygons=tuple(_read_polygon(polygon) for polygon in row["polygons"]),
        ))
    return samples


def score_page(text: str, polygons: Sequence[Polygon], sample: Sample) -> PageScore:
    reference = _scoring_text(sample.text)
    edits = _edit_distance(reference, _scoring_text(text))
    matches = _match_document_lines(polygons, sample.polygons)
    return PageScore(edits, len(reference), len(matches), len(polygons), len(sample.polygons))


def _score_document_lines(lines, sample: Sample) -> tuple[int, int] | None:
    expected = [_scoring_text(text) for text in sample.text.splitlines()]
    if len(expected) != len(sample.polygons):
        return None
    matches = _match_document_lines([line.polygon for line in lines], sample.polygons)
    predicted = [_scoring_text(line.text) for line in lines]
    edits = sum(_edit_distance(expected[reference], predicted[actual]) for actual, reference in matches.items())
    edits += sum(len(text) for index, text in enumerate(expected) if index not in matches.values())
    edits += sum(len(text) for index, text in enumerate(predicted) if index not in matches)
    return edits, sum(map(len, expected))


def _match_document_lines(polygons: Sequence[Polygon], labels: Sequence[Polygon]) -> dict[int, int]:
    candidates = []
    for predicted_index, predicted in enumerate(polygons):
        for reference_index, expected in enumerate(labels):
            overlap = _polygon_iou(predicted, expected)
            if overlap >= 0.5:
                candidates.append((overlap, predicted_index, reference_index))
    matched_predictions: dict[int, int] = {}
    matched_references: set[int] = set()
    for _, predicted_index, reference_index in sorted(candidates, reverse=True):
        if predicted_index not in matched_predictions and reference_index not in matched_references:
            matched_predictions[predicted_index] = reference_index
            matched_references.add(reference_index)

    return matched_predictions


def _read_polygon(value: object) -> Polygon:
    if not isinstance(value, list) or len(value) != 4 or any(
        not isinstance(point, list) or len(point) != 2 or any(
            type(coordinate) not in (int, float) or not isfinite(coordinate)
            for coordinate in point
        )
        for point in value
    ):
        raise ValueError("Each reference polygon must have four finite x/y points.")
    top_left, top_right, bottom_right, bottom_left = (tuple(point) for point in value)
    return top_left, top_right, bottom_right, bottom_left


def _polygon_iou(left: Polygon, right: Polygon) -> float:
    first = np.float32(left)
    second = np.float32(right)
    intersection, _ = cv2.intersectConvexConvex(first, second)
    union = cv2.contourArea(first) + cv2.contourArea(second) - intersection
    return intersection / union if union > 0 else 0.0


def _latency(values: list[float]) -> dict[str, float]:
    return {"p50": median(values), "p95": sorted(values)[ceil(0.95 * len(values)) - 1]}


def _quality(scores: list[dict[str, int]]) -> dict[str, float | None]:
    counts = {key: sum(row[key] for row in scores) for key in scores[0]}
    matches = counts["matches"]
    predicted = counts["predicted_lines"]
    reference = counts["reference_lines"]
    characters = counts["reference_characters"]
    return {
        "cer": counts["edits"] / characters if characters else None,
        "line_precision": matches / predicted if predicted else None,
        "line_recall": matches / reference if reference else None,
        "line_f1": 2 * matches / (predicted + reference) if predicted + reference else None,
    }


if __name__ == "__main__":
    main()
