import numpy as np
from PIL import Image

from app.ocr.preprocess import gaussian_frequency_filter, preprocess_for_detection, sharpen_for_ocr


def test_shadow_uses_retinex_and_reduces_background_brightness_difference():
    source = Image.new("RGB", (128, 96), (208, 208, 208))
    source.paste((64, 64, 64), (0, 0, 64, 96))

    working, preprocessing, before = preprocess_for_detection(source, 128)

    assert preprocessing.method == "retinex"
    assert abs(working.getpixel((16, 48))[0] - working.getpixel((112, 48))[0]) < 10
    assert before[64] == before[208] == 6144
    assert source.getpixel((16, 48)) == (64, 64, 64)


def test_gaussian_frequency_filter_smooths_detail_without_changing_a_flat_field():
    flat = np.full((1, 7), 137, dtype=np.float32)
    np.testing.assert_allclose(gaussian_frequency_filter(flat, 1), flat)

    levels = np.tile([110, 146], (9, 8)).astype(np.float32)
    blurred = gaussian_frequency_filter(levels, 1)

    assert blurred.shape == levels.shape
    assert np.ptp(blurred) < 1
    np.testing.assert_allclose(blurred.mean(), levels.mean())


def test_sharpening_preserves_slow_variations_and_boosts_fine_detail():
    x = np.arange(256)
    slow = np.rint(128 + 48 * np.cos(2 * np.pi * x / 16)).astype(np.uint8)
    fine = np.tile([110, 146], 128).astype(np.uint8)
    channels = np.stack((slow, fine, np.full_like(slow, 137)), axis=-1)
    source = Image.fromarray(np.tile(channels, (9, 1, 1)))

    sharpened = np.asarray(sharpen_for_ocr(source))

    assert sharpened.shape == (9, 256, 3)
    assert np.ptp(sharpened[:, 32:-32, 0]) <= np.ptp(slow) + 2
    assert np.ptp(sharpened[:, 32:-32, 1]) >= 1.6 * np.ptp(fine)
    assert np.all(sharpened[:, :, 2] == 137)
