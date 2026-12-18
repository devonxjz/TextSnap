import pytest
from PIL import Image, ImageDraw

from app.ocr.detection import ScoredBox, detect_with_morphology
from scripts.detection_study import evaluate_detection


def test_ranked_average_precision_excludes_ignored_regions():
    expected = ((0., 0.), (10., 0.), (10., 10.), (0., 10.))
    ignored = ((20., 0.), (30., 0.), (30., 10.), (20., 10.))
    wrong = ((40., 0.), (50., 0.), (50., 10.), (40., 10.))
    metrics = evaluate_detection([(
        [ScoredBox(ignored, 0.99), ScoredBox(wrong, 0.9), ScoredBox(expected, 0.8)],
        [expected], [ignored],
    )])

    assert metrics["precision_50"] == 0.5
    assert metrics["recall_50"] == 1
    assert metrics["map_50_95"] == pytest.approx(0.5)


def test_morphology_groups_nearby_strokes_and_leaves_blank_pages_empty():
    image = Image.new("RGB", (320, 120), "white")
    assert detect_with_morphology(image) == []
    ink = ImageDraw.Draw(image)
    for x in (50, 55, 60, 65, 70):
        ink.rectangle((x, 30, x + 2, 43), fill="black")

    box, = detect_with_morphology(image)
    assert box.polygon[0] == (50, 30)
    assert box.polygon[2] == (72, 43)
