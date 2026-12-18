import pytest

from scripts.prepare_sroie import make_annotation


def test_sroie_annotation_uses_image_pixels_and_keeps_words_aligned():
    annotation = make_annotation("receipt.jpg", 100, 80, [" A \n B  ", "outside"],
                                 [[-3, 10, 120, 25], [105, 11, 130, 25]])

    assert annotation["text"] == "A B"
    assert annotation["polygons"] == [[(0, 10), (99, 10), (99, 25), (0, 25)]]
    with pytest.raises(ValueError):
        make_annotation("receipt.jpg", 100, 80, ["A"], [])
