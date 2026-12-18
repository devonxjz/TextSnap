"""Compare PP-OCR and morphology on the same labeled text regions."""

import argparse
import json
import os
from collections.abc import Sequence
from contextlib import redirect_stdout
from dataclasses import replace
from itertools import islice
from pathlib import Path
from sys import stderr
from time import perf_counter
from typing import TypeAlias

import cv2
from shapely import STRtree

from app.image_io import decode_image
from app.ocr.detection import ScoredBox, detect_with_morphology, load_scored_detector
from app.ocr.pipeline import _to_source
from app.ocr.preprocess import preprocess_for_detection
from app.ocr.types import Polygon
from scripts.benchmark_ocr import load_samples
from scripts.icdar import _shape, iter_scene_samples

DetectionPage: TypeAlias = tuple[Sequence[ScoredBox], Sequence[Polygon], Sequence[Polygon]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--icdar-images", type=Path)
    parser.add_argument("--icdar-labels", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if bool(args.icdar_images) != bool(args.icdar_labels) or bool(args.manifest) == bool(args.icdar_images):
        parser.error("Use --manifest or both ICDAR paths.")
    if args.limit is not None and args.limit < 1:
        parser.error("The limit must be positive.")
    if args.manifest:
        inputs = ((sample.image.read_bytes(), sample.polygons, ()) for sample in load_samples(args.manifest))
    else:
        inputs = (
            (sample.image, [line.polygon for line in sample.words if line.text != "###"],
             [line.polygon for line in sample.words if line.text == "###"])
            for sample in iter_scene_samples(args.icdar_images, args.icdar_labels)
        )
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    cv2.setNumThreads(2)
    pages: dict[str, list[DetectionPage]] = {"pp_ocr": [], "otsu_closing": []}
    elapsed = dict.fromkeys(pages, 0.0)
    with redirect_stdout(stderr):
        paddle = load_scored_detector(Path("weights/PP-OCRv5_mobile_det"), cpu_threads=2)
        for index, (encoded, target, ignore) in enumerate(islice(inputs, args.limit)):
            source = decode_image(encoded)
            working, _, _ = preprocess_for_detection(source, 960)
            for name, detector in (("pp_ocr", paddle), ("otsu_closing", detect_with_morphology)):
                if index == 0:
                    detector(working)
                started = perf_counter()
                detected = detector(working)
                elapsed[name] += (perf_counter() - started) * 1000
                boxes = [replace(box, polygon=_to_source(box.polygon, working.size, source.size)) for box in detected]
                pages[name].append((boxes, target, ignore))
            if (index + 1) % 100 == 0:
                print(f"Detection study: {index + 1} images", file=stderr, flush=True)
    count = len(pages["pp_ocr"])
    if not count:
        parser.error("No evaluation pages.")
    print(json.dumps({"pages": count, "detector_max_side": 960, "results": {
        name: {**evaluate_detection(group), "mean_detection_ms": elapsed[name] / count}
        for name, group in pages.items()
    }}, indent=2))


def evaluate_detection(pages: Sequence[DetectionPage]) -> dict[str, float | int]:
    reference_count = sum(len(targets) for _, targets, _ in pages)
    if not reference_count:
        raise ValueError("Average precision needs at least one reference box.")
    ranked = []
    for index, (predictions, targets, ignored) in enumerate(pages):
        shapes = [_shape(polygon) for polygon in targets]
        ignore = [_shape(polygon) for polygon in ignored]
        locations = STRtree(shapes)
        ignore_locations = STRtree(ignore)
        for prediction in predictions:
            shape = _shape(prediction.polygon)
            if shape.area and any(shape.intersection(ignore[region]).area > shape.area * 0.5
                                  for region in ignore_locations.query(shape)):
                continue
            overlaps = []
            for target_index in locations.query(shape):
                target = shapes[target_index]
                intersection = shape.intersection(target).area
                union = shape.area + target.area - intersection
                if union and intersection >= 0.5 * union:
                    overlaps.append((intersection / union, target_index))
            ranked.append((prediction.score, index, sorted(overlaps, reverse=True)))
    ranked.sort(key=lambda item: -item[0])
    scores = [_match_ranked(ranked, threshold / 100, reference_count) for threshold in range(50, 96, 5)]
    ap50, matches = scores[0]
    return {
        "references": reference_count, "predictions": len(ranked),
        "precision_50": len(matches) / len(ranked) if ranked else 0.0,
        "recall_50": len(matches) / reference_count,
        "f1_50": 2 * len(matches) / (len(ranked) + reference_count),
        "mean_matched_iou_50": sum(matches) / len(matches) if matches else 0.0,
        "ap_50": ap50, "map_50_95": sum(ap for ap, _ in scores) / len(scores),
    }


def _match_ranked(ranked, threshold: float, reference_count: int) -> tuple[float, list[float]]:
    used = set()
    matches = []
    precision_at_count = [0.0] * (reference_count + 1)
    for rank, (_, page, overlaps) in enumerate(ranked, 1):
        for iou, target in overlaps:
            if iou < threshold:
                break
            if (page, target) not in used:
                used.add((page, target))
                matches.append(iou)
                break
        count = len(matches)
        precision_at_count[count] = max(precision_at_count[count], count / rank)
    for count in range(reference_count - 1, -1, -1):
        precision_at_count[count] = max(precision_at_count[count], precision_at_count[count + 1])
    return sum(precision_at_count[(percent * reference_count + 99) // 100] for percent in range(101)) / 101, matches


if __name__ == "__main__":
    main()
