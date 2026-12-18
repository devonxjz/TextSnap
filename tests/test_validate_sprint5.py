from PIL import Image, ImageOps

from scripts.validate_sprint5 import _turn


def test_turned_labels_follow_pil_expand_rotation():
    size = (7, 4)
    for angle in (90, 180, 270):
        for x, y in ((0, 0), (6, 0), (6, 3), (0, 3), (2, 1)):
            image = Image.new("L", size, 255)
            image.putpixel((x, y), 0)

            left, top, _, _ = ImageOps.invert(image.rotate(angle, expand=True)).getbbox()

            assert _turn(((x, y),), angle, size) == ((left, top),)
