import json
from zipfile import ZipFile

import pytest

from scripts.benchmark_ocr import load_samples, score_page
from app.ocr.types import OcrLine
from scripts.icdar import iter_scene_samples, parse_scene_labels, score_scene


def test_scoring_counts_character_edits_and_matches_each_line_at_most_once(tmp_path):
    box = [[1, 1], [16, 1], [16, 10], [1, 10]]
    manifest = tmp_path / "pages.json"
    manifest.write_text(
        json.dumps([{"image": "page.png", "language": "vi", "text": "Đèn sáng", "polygons": [box]}]),
        encoding="utf-8",
    )
    sample, = load_samples(manifest)

    assert sample.image == tmp_path / "page.png"
    score = score_page("Đen   sáng", sample.polygons * 2, sample)

    assert (score.edits, score.reference_characters) == (1, 8)
    assert (score.matches, score.predicted_lines, score.reference_lines) == (1, 2, 1)


def test_manifest_rejects_invalid_quadrilaterals(tmp_path):
    manifest = tmp_path / "pages.json"
    manifest.write_text(
        '[{"image":"page.png","language":"vi","text":"Chữ","polygons":[[[1, 2]]]}]',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="four"):
        load_samples(manifest)


def test_icdar_scoring_ignores_unreadable_words_and_counts_missing_and_wrong_transcriptions():
    words = parse_scene_labels(
        "\ufeff0,0,12,0,12,12,0,12,Hello\r\n"
        "20,0,32,0,32,12,20,12,###\r\n"
        "40,0,52,0,52,12,40,12,word,\r\n"
        "60,0,72,0,72,12,60,12,Lost\r\n".encode()
    )
    predictions = (
        OcrLine("HELLO", words[0].polygon), OcrLine("duplicate", words[0].polygon),
        OcrLine("unreadable", words[1].polygon), OcrLine("word", words[2].polygon),
    )

    score = score_scene(predictions, words)

    assert words[2].text == "word,"
    assert (score.detection_matches, score.end_to_end_matches) == (2, 1)
    assert (score.predicted_words, score.reference_words, score.ignored_predictions) == (3, 3, 1)
    assert (score.edits, score.reference_characters) == (18, 14)


@pytest.mark.parametrize("use_zip", [True, False])
def test_icdar_pairs_images_with_labels_by_image_id(tmp_path, use_zip):
    image_name = "img_12.jpg"
    labels = tmp_path / "labels.zip"
    with ZipFile(labels, "w") as archive:
        archive.writestr("gt_img_12.txt", "1,1,7,1,7,6,1,6,HELLO")
    if use_zip:
        images = tmp_path / "images.zip"
        with ZipFile(images, "w") as archive:
            archive.writestr(image_name, b"encoded image")
    else:
        images = tmp_path
        (images / image_name).write_bytes(b"encoded image")

    sample, = iter_scene_samples(images, labels)

    assert (sample.name, sample.image, sample.words[0].text) == (image_name, b"encoded image", "HELLO")


def test_icdar_rejects_mismatched_image_and_label_ids(tmp_path):
    (tmp_path / "img_1.jpg").touch()
    labels = tmp_path / "labels.zip"
    with ZipFile(labels, "w") as archive:
        archive.writestr("gt_img_2.txt", "1,1,7,1,7,6,1,6,HELLO")

    with pytest.raises(ValueError, match="do not match"):
        list(iter_scene_samples(tmp_path, labels))


