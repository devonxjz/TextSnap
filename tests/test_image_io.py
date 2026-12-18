from io import BytesIO

import pytest
from PIL import Image

from app.image_io import decode_image


def test_decode_applies_exif_orientation_to_rgb_source():
    image = Image.new("RGB", (60, 30), "blue")
    image.paste("red", (0, 0, 30, 30))
    exif = image.getexif()
    exif[274] = 6
    encoded = BytesIO()
    image.save(encoded, format="JPEG", exif=exif)

    source = decode_image(encoded.getvalue())

    assert source.mode == "RGB"
    assert source.size == (30, 60)
    assert source.getexif().get(274) is None
    red, _, blue = source.getpixel((15, 10))
    assert red > 200 and blue < 30


@pytest.mark.parametrize(
    ("mode", "background", "ink"),
    [("RGBA", (0, 0, 0, 0), (0, 0, 0, 255)), ("LA", (0, 0), (0, 255))],
)
def test_decode_composites_a_transparent_png_onto_white_so_black_text_survives(mode, background, ink):
    image = Image.new(mode, (40, 20), background)
    image.paste(ink, (10, 5, 30, 15))
    encoded = BytesIO()
    image.save(encoded, format="PNG")

    source = decode_image(encoded.getvalue())

    assert source.mode == "RGB"
    assert source.getpixel((0, 0)) == (255, 255, 255)
    assert source.getpixel((20, 10)) == (0, 0, 0)


@pytest.mark.parametrize(
    ("content", "limits", "error"),
    [
        ("broken", {}, "invalid"),
        ("GIF", {}, "JPEG or PNG"),
        ("PNG", {"max_bytes": 1}, "byte limit"),
        ("PNG", {"max_pixels": 11}, "pixel limit"),
    ],
)
def test_decode_rejects_invalid_or_oversize_input(content, limits, error):
    encoded = BytesIO(b"damaged image")
    if content != "broken":
        encoded.seek(0)
        Image.new("RGB", (4, 3)).save(encoded, format=content)

    with pytest.raises(ValueError, match=error):
        decode_image(encoded.getvalue(), **limits)
