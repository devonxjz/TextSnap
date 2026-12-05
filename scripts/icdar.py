from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image
from shapely.geometry import Polygon as Shape
from shapely.geometry.base import BaseGeometry

from app.image_io import decode_image
from app.ocr.types import OcrLine, Polygon
from scripts.metrics import edit_distance, scoring_text


@dataclass(frozen=True, slots=True)
class SceneSample:
    name: str
    image: bytes
    words: tuple[OcrLine, ...]


@dataclass(frozen=True, slots=True)
class SceneScore:
    detection_matches: int
    end_to_end_matches: int
    predicted_words: int
    reference_words: int
    ignored_predictions: int
    edits: int
    reference_characters: int


def iter_scene_samples(images: Path, labels: Path) -> Iterator[SceneSample]:
    with ExitStack() as stack:
        label_zip = stack.enter_context(ZipFile(labels))
        label_ids = _index_names(label_zip.namelist(), "gt_img_", ".txt")
        if images.is_dir():
            image_ids = _index_names([path.name for path in images.iterdir() if path.is_file()], "img_", ".jpg")

            def read_image(name: str) -> bytes:
                return (images / name).read_bytes()
        else:
            image_zip = stack.enter_context(ZipFile(images))
            image_ids = _index_names(image_zip.namelist(), "img_", ".jpg")
            read_image = image_zip.read
        if not image_ids or image_ids.keys() != label_ids.keys():
            raise ValueError("ICDAR image and label IDs do not match.")
        for image_id, name in sorted(image_ids.items()):
            words = parse_scene_labels(label_zip.read(label_ids[image_id]))
            yield SceneSample(PurePosixPath(name).name, read_image(name), words)


def _index_names(names: Sequence[str], prefix: str, extension: str) -> dict[int, str]:
    index = {}
    for name in names:
        path = PurePosixPath(name)
        suffix = path.stem.removeprefix(prefix)
        if path.suffix == extension and path.stem.startswith(prefix) and suffix.isascii() and suffix.isdecimal():
            image_id = int(suffix)
            if image_id in index:
                raise ValueError(f"Duplicate ICDAR image ID {image_id}.")
            index[image_id] = name
    return index


def parse_scene_labels(data: bytes) -> tuple[OcrLine, ...]:
    words = []
    for number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split(",", 8)
        try:
            x1, y1, x2, y2, x3, y3, x4, y4 = map(int, fields[:8])
            transcription = fields[8]
        except (ValueError, IndexError) as error:
            raise ValueError(f"Invalid ICDAR annotation on line {number}.") from error
        words.append(OcrLine(scoring_text(transcription), ((x1, y1), (x2, y2), (x3, y3), (x4, y4))))
    return tuple(words)


def iter_recognition_crops(path: Path) -> Iterator[tuple[Image.Image, str]]:
    try:
        from pyarrow.parquet import ParquetFile
    except ModuleNotFoundError as error:
        raise ValueError("The recognition Parquet requires PyArrow in the benchmark environment.") from error

    with ParquetFile(path) as dataset:
        for batch in dataset.iter_batches(batch_size=64, columns=["image", "text"]):
            for row in batch.to_pylist():
                yield decode_image(row["image"]["bytes"]), row["text"]


def score_scene(predictions: Sequence[OcrLine], words: Sequence[OcrLine]) -> SceneScore:
    ignored = [_shape(word.polygon) for word in words if word.text == "###"]
    reference = [word for word in words if word.text != "###"]
    care_shapes = [_shape(word.polygon) for word in reference]
    scored = []
    candidates = []
    for prediction in predictions:
        shape = _shape(prediction.polygon)
        if shape.area > 0 and any(shape.intersection(region).area > 0.5 * shape.area for region in ignored):
            continue
        predicted_index = len(scored)
        scored.append(scoring_text(prediction.text))
        for reference_index, region in enumerate(care_shapes):
            intersection = shape.intersection(region).area
            union = shape.area + region.area - intersection
            if intersection > 0.5 * union:
                candidates.append((intersection / union, predicted_index, reference_index))

    expected = [scoring_text(word.text) for word in reference]
    detection = _match_pairs(candidates)
    end_to_end = _match_pairs([
        (iou, predicted, expected_index) for iou, predicted, expected_index in candidates
        if scored[predicted].casefold() == expected[expected_index].casefold()
    ])
    matched_predictions = set(detection)
    matched_reference = set(detection.values())
    edits = sum(edit_distance(expected[truth], scored[prediction]) for prediction, truth in detection.items())
    edits += sum(len(text) for index, text in enumerate(expected) if index not in matched_reference)
    edits += sum(len(text) for index, text in enumerate(scored) if index not in matched_predictions)
    return SceneScore(len(detection), len(end_to_end), len(scored), len(expected),
                      len(predictions) - len(scored), edits, sum(map(len, expected)))


def _shape(coordinates: Polygon) -> BaseGeometry:
    polygon = Shape(coordinates)
    return polygon if polygon.is_valid else polygon.buffer(0)


def _match_pairs(candidates: Sequence[tuple[float, int, int]]) -> dict[int, int]:
    matches = {}
    matched_reference = set()
    for _, predicted, reference in sorted(candidates, key=lambda candidate: -candidate[0]):
        if predicted not in matches and reference not in matched_reference:
            matches[predicted] = reference
            matched_reference.add(reference)
    return matches
