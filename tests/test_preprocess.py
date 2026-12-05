import numpy as np
from PIL import Image

from app.ocr.preprocess import preprocess_for_detection


def test_shadow_uses_retinex_and_reduces_background_brightness_difference():
    source = Image.new("RGB", (128, 96), (208, 208, 208))
    source.paste((64, 64, 64), (0, 0, 64, 96))

    working, preprocessing, before = preprocess_for_detection(source, 128)

    assert preprocessing.method == "retinex"
    assert abs(working.getpixel((16, 48))[0] - working.getpixel((112, 48))[0]) < 10
    assert before[64] == before[208] == 6144
    assert source.getpixel((16, 48)) == (64, 64, 64)


def test_gaussian_frequency_filter_controls_detail_without_changing_a_flat_field():
    from app.ocr.preprocess import gaussian_frequency_filter

    flat = np.full((1, 7), 137, dtype=np.float32)
    np.testing.assert_allclose(gaussian_frequency_filter(flat, 1, detail_gain=1.7), flat)

    levels = np.tile([110, 146], (9, 8)).astype(np.float32)
    blurred = gaussian_frequency_filter(levels, 1, detail_gain=0)
    sharpened = gaussian_frequency_filter(levels, 1, detail_gain=1.7)

    assert blurred.shape == sharpened.shape == levels.shape
    assert np.ptp(blurred) < 1 < np.ptp(levels) < np.ptp(sharpened)
    np.testing.assert_allclose([blurred.mean(), sharpened.mean()], levels.mean())
