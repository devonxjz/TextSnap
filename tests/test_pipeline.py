import pytest
from PIL import Image, ImageDraw, ImageFilter

from app.ocr.pipeline import run_ocr
from app.ocr.ui_text import clean_ui_text


def _read_hello(crops):
    return ["Hello"] * len(crops)


def test_source_polygons_and_text_stay_linked_in_reading_order_after_resize():
    source = Image.new("RGB", (200, 100), "white")
    source.paste("red", (20, 12, 140, 38))
    source.paste("blue", (20, 52, 140, 78))

    def detect(image):
        assert image.size == (100, 50)
        return (
            ((10, 26), (70, 26), (70, 39), (10, 39)),
            ((10, 6), (70, 6), (70, 19), (10, 19)),
        )

    def recognize(crops):
        texts_by_color = {
            (255, 0, 0): "Ho\u0323 va\u0300 te\u0302n / Full name",
            (0, 0, 255): "Next line.",
        }
        return [texts_by_color[crop.getpixel((crop.width // 2, crop.height // 2))] for crop in crops]

    result = run_ocr(source, detect, recognize, detector_max_side=100)

    assert result.text == "Họ và tên / Full name\nNext line."
    assert result.image_size == (200, 100)
    assert [line.polygon for line in result.lines] == [
        ((20, 12), (140, 12), (140, 38), (20, 38)),
        ((20, 52), (140, 52), (140, 78), (20, 78)),
    ]
    assert not result.warnings
    assert result.timings_ms.total > 0


def test_dark_page_uses_enhancement_for_detection_and_source_pixels_for_recognition():
    source = Image.new("RGB", (60, 30), (32, 32, 32))

    def detect(image):
        assert image.getpixel((0, 0)) == (84, 84, 84)
        return (((2, 3), (20, 3), (20, 12), (2, 12)),)

    def recognize(crops):
        crop, = crops
        assert crop.getpixel((crop.width // 2, crop.height // 2)) == (32, 32, 32)
        return ("Tiếng Việt",)

    result = run_ocr(source, detect, recognize)

    assert result.text == "Tiếng Việt"
    assert result.preprocessing.method == "log"


def test_recovers_word_spacing_only_when_the_gap_and_split_reading_agree():
    source = Image.new("RGB", (220, 160), "white")
    draw = ImageDraw.Draw(source)
    rows = (
        (25, (25, 35, 45, 67, 77, 87)),
        (70, (25, 35, 45, 55, 65, 75)),
        (115, (25, 35, 45, 67, 77, 87)),
    )
    boxes = []
    for y, starts in rows:
        for x in starts:
            draw.rectangle((x, y, x + 7, y + 15), fill="black")
        boxes.append(((20, y - 5), (104, y - 5), (104, y + 23), (20, y + 23)))

    def recognize(crops):
        if len(crops) == 3:
            return "Northgate", "Unbroken", "Westend"
        assert len(crops) == 4
        return "North", "gate", "West", "and"

    result = run_ocr(source, lambda image: boxes, recognize)

    assert result.text == "North gate\nUnbroken\nWestend"


def test_certificate_with_bright_text_on_black_normalizes_detection_and_recognition():
    source = Image.new("RGB", (240, 120), "black")
    source.paste("white", (100, 40, 120, 60))

    def detect(image):
        assert image.getpixel((0, 0)) == (255, 255, 255)
        assert image.getpixel((105, 45)) == (0, 0, 0)
        return (((90, 35), (130, 35), (130, 65), (90, 65)),)

    def recognize(crops):
        crop, = crops
        assert crop.getpixel((0, 0)) == (255, 255, 255)
        assert crop.getpixel((crop.width // 2, crop.height // 2)) == (0, 0, 0)
        return ("CERTIFICATE OF PARTICIPATION",)

    result = run_ocr(source, detect, recognize)

    assert result.text == "CERTIFICATE OF PARTICIPATION"
    assert result.preprocessing.method == "invert"
    assert result.lines[0].polygon == ((90, 35), (130, 35), (130, 65), (90, 65))
    assert source.getpixel((0, 0)) == (0, 0, 0)


def test_certificate_omits_inline_logo_and_standalone_decoration_but_keeps_a_letter():
    source = Image.new("RGB", (320, 160), "black")
    draw = ImageDraw.Draw(source)
    for x in (40, 56, 72, 88, 104, 184, 200, 216, 232, 248):
        draw.rectangle((x, 36, x + 8, 53), fill="white")
    draw.rectangle((133, 25, 148, 63), fill="white")
    draw.rectangle((151, 25, 165, 63), fill="white")
    draw.line((132, 25, 132, 63), fill=(55, 55, 55))
    draw.polygon(((115, 94), (119, 106), (133, 112), (119, 116), (115, 130),
                  (111, 116), (97, 112), (111, 106)), fill="white")
    draw.rectangle((237, 104, 241, 120), fill="white")
    boxes = (
        ((25, 22), (270, 22), (270, 66), (25, 66)),
        ((94, 91), (136, 91), (136, 133), (94, 133)),
        ((231, 99), (248, 99), (248, 125), (231, 125)),
    )

    def recognize(crops):
        heading, logo, letter = crops
        assert heading.getpixel((heading.width // 2, heading.height // 2)) == (255, 255, 255)
        assert heading.getpixel((110, heading.height // 2)) == (255, 255, 255)
        return ("Organised by: GenAl Fund", "c", "I")

    result = run_ocr(source, lambda image: boxes, recognize)

    assert result.text == "Organised by: GenAI Fund\nI"
    assert tuple(line.polygon for line in result.lines) == (boxes[0], boxes[2])


def test_certificate_repairs_a_date_separator_only_when_the_crop_contains_a_dash():
    source = Image.new("RGB", (300, 180), "black")
    draw = ImageDraw.Draw(source)
    for y in (20, 65):
        for index, char in enumerate("July 8?12, 2026"):
            x = 25 + 15 * index
            if char.isalnum():
                draw.rectangle((x, y, x + 10, y + 17), fill="white")
            elif char == ",":
                draw.rectangle((x, y + 15, x + 3, y + 21), fill="white")
        if y == 20:
            draw.rectangle((115, y + 8, 125, y + 9), fill="white")
        else:
            draw.rectangle((119, y + 2, 123, y + 13), fill="white")
            draw.rectangle((119, y + 15, 122, y + 17), fill="white")
    boxes = tuple(((19, y - 5), (255, y - 5), (255, y + 24), (19, y + 24)) for y in (20, 65))

    result = run_ocr(source, lambda image: boxes, lambda crops: ("July 8?12, 2026",) * len(crops))

    assert result.text == "July 8–12, 2026\nJuly 8?12, 2026"


def test_certificate_restores_ai_in_a_phrase_confirmed_by_the_heading():
    source = Image.new("RGB", (320, 200), "black")
    for y in (20, 55, 90, 125, 160):
        source.paste("white", (40, y + 5, 90, y + 13))
    boxes = tuple(((35, y), (265, y), (265, y + 18), (35, y + 18)) for y in (20, 55, 90, 125, 160))
    recognized = (
        "AGENTIC AI BUILD WEEK",
        "for participating in Agentic Al Build Week 2026",
        "Thanks to Al Tran",
        "Agentic Al Build Day",
        "Agentic AL Build Week",
    )

    result = run_ocr(source, lambda image: boxes, lambda crops: recognized)

    expected = (recognized[0], "for participating in Agentic AI Build Week 2026", *recognized[2:])
    assert tuple(line.text for line in result.lines) == expected
    assert result.text == "\n".join(expected)
    assert tuple(line.polygon for line in result.lines) == boxes


def test_rescan_maps_overlapping_tiles_and_reads_duplicate_lines_only_once():
    source = Image.new("RGB", (240, 160), "white")
    first_box = ((10, 10), (30, 10), (30, 16), (10, 16))
    tile_box = ((16, 16), (48, 16), (48, 25.6), (16, 25.6))
    detections = iter(((first_box,), (tile_box,), (), (), (tile_box,)))
    sizes = []

    def detect(image):
        sizes.append(image.size)
        return next(detections)

    def recognize(crops):
        assert len(crops) == 2
        return ("First line", "Recovered line")

    result = run_ocr(source, detect, recognize, detector_max_side=120, rescan="on")

    assert sizes == [(120, 80)] * 5
    assert result.text == "First line\nRecovered line"
    assert tuple(line.polygon for line in result.lines) == (
        ((20, 20), (60, 20), (60, 32), (20, 32)),
        ((110, 80), (150, 80), (150, 92), (110, 92)),
    )
    assert result.timings_ms.rescan > 0


def test_rescan_skips_a_blank_page_but_retries_after_missing_visible_text():
    source = Image.new("RGB", (240, 160), "white")
    calls = []

    def detect(image):
        calls.append(image.size)
        return ()

    result = run_ocr(source, detect, lambda crops: (), detector_max_side=120, rescan="on")
    assert calls == [(120, 80)]
    assert result.timings_ms.rescan is None

    for x in range(20, 150, 12):
        source.paste("black", (x, 42, x + 5, 55))
    calls.clear()
    result = run_ocr(source, detect, lambda crops: (), detector_max_side=120, rescan="on")
    assert calls == [(120, 80)] * 5
    assert result.warnings == ("no_text_detected",)


def test_ui_screenshot_reads_sidebar_and_cards_as_blocks_and_skips_control_icons():
    source = Image.new("RGB", (480, 320), (250, 250, 250))
    draw = ImageDraw.Draw(source)
    draw.rectangle((0, 0, 89, 319), fill="white")
    draw.line((90, 0, 90, 319), fill=(222, 222, 222))
    draw.line((91, 36, 479, 36), fill=(224, 224, 224))
    draw.rectangle((100, 80, 340, 205), fill="white")
    draw.rectangle((354, 80, 471, 153), fill=(250, 244, 225))
    draw.rectangle((112, 125, 212, 146), outline=(213, 213, 213))
    draw.rectangle((225, 125, 324, 146), outline=(213, 213, 213))
    entries = (
        ("Search", (107, 10, 150, 23), (40, 40, 40)),
        ("Title", (108, 50, 148, 65), (50, 50, 50)),
        ("Settings", (109, 95, 162, 110), (60, 60, 60)),
        ("Tip", (365, 103, 403, 118), (70, 70, 70)),
        ("Menu item", (12, 109, 61, 123), (80, 80, 80)),
        ("0", (73, 110, 81, 123), (185, 185, 185)),
        ("Difficulty", (116, 112, 151, 122), (130, 130, 130)),
        ("Pairs", (228, 112, 261, 122), (140, 140, 140)),
        ("Y", (194, 131, 204, 139), (100, 100, 100)),
        ("0", (118, 130, 128, 142), (90, 90, 90)),
        ("10", (228, 130, 246, 142), (150, 150, 150)),
        ("Another menu item", (12, 180, 78, 194), (110, 110, 110)),
        ("Help", (12, 215, 62, 230), (120, 120, 120)),
    )
    boxes = []
    menu_labels = {"Menu item", "Another menu item", "Help"}
    for text, (left, top, right, bottom), color in entries:
        if text == "Y":
            draw.line(((left, top + 1), ((left + right) // 2, bottom - 1), (right, top + 1)), fill=color, width=2)
        elif text in menu_labels:
            draw.rectangle((left + 1, top + 2, left + 8, bottom - 2), fill=(34, 34, 34))
            draw.rectangle((left + 18, top, right, bottom), fill=color)
        else:
            draw.rectangle((left, top, right, bottom), fill=color)
        boxes.append(((left, top), (right, top), (right, bottom), (left, bottom)))
    labels = {color: text for text, _, color in entries}

    def recognize(crops):
        readings = []
        for crop in crops:
            label = labels[crop.getpixel((crop.width // 2, crop.height // 2))]
            if label in menu_labels:
                assert (34, 34, 34) not in crop.getdata()
            readings.append(label)
        return readings

    result = run_ocr(source, lambda image: tuple(boxes), recognize)

    assert result.text == "Search\n\nMenu item\n0\nAnother menu item\nHelp\n\nTitle\n\nSettings\nDifficulty\n0\nPairs\n10\n\nTip"
    assert tuple(line.text for line in result.lines) == (
        "Search", "Menu item", "0", "Another menu item", "Help", "Title", "Settings", "Difficulty", "0", "Pairs", "10", "Tip",
    )


def test_ui_ending_requires_pixels_matching_the_missing_punctuation():
    crop = Image.new("RGB", (64, 24), "white")
    draw = ImageDraw.Draw(crop)
    draw.rectangle((36, 9, 43, 17), fill="black")
    draw.line((39, 7, 41, 7), fill="black")
    draw.rectangle((47, 8, 48, 14), fill="black")
    assert clean_ui_text("Thử nhé", crop) == "Thử nhé"

    draw.point((47, 17), fill="gray")
    assert clean_ui_text("Thử nhé", crop) == "Thử nhé!"
    assert clean_ui_text("Thử nhé!", crop) == "Thử nhé!"

    draw.rectangle((45, 5, 56, 19), fill="white")
    draw.line(((46, 6), (48, 8), (48, 15), (46, 18)), fill="black", width=2)
    assert clean_ui_text("(thử)", crop) == "(thử)"

    draw.point((52, 16), fill="gray")
    assert clean_ui_text("(thử)", crop) == "(thử)."


def test_blank_page_returns_success_without_calling_recognizer():
    source = Image.new("RGB", (20, 30), "white")

    def recognize(crops):
        raise AssertionError("A blank page has no crops to recognize")

    result = run_ocr(source, lambda image: (), recognize)

    assert (result.text, result.lines, result.warnings) == ("", (), ("no_text_detected",))
    assert result.timings_ms.recognition == 0


def test_lines_that_read_as_blank_text_warn_like_a_blank_page():
    source = Image.new("RGB", (60, 30), "white")

    result = run_ocr(
        source, lambda image: (((2, 3), (20, 3), (20, 12), (2, 12)),), lambda crops: [" "] * len(crops),
    )

    assert (result.text, result.lines, result.warnings) == ("", (), ("no_text_detected",))


@pytest.mark.parametrize(
    ("paper", "ink", "blur", "warnings"),
    [
        ((255, 255, 255), (0, 0, 0), 0, ()),
        ((84, 84, 84), (32, 32, 32), 0, ()),
        ((255, 255, 255), (0, 0, 0), 5, ("image_blurred",)),
    ],
)
def test_warns_to_reshoot_only_when_every_text_crop_is_too_soft(paper, ink, blur, warnings):
    page = Image.new("RGB", (200, 60), paper)
    draw = ImageDraw.Draw(page)
    for x in range(40, 160, 12):
        draw.rectangle((x, 20, x + 7, 45), fill=ink)
    if blur:
        page = page.filter(ImageFilter.GaussianBlur(blur))

    result = run_ocr(page, lambda image: (((30, 10), (170, 10), (170, 55), (30, 55)),), _read_hello)

    assert result.text == "Hello"
    assert result.warnings == warnings


def test_warns_about_glare_when_a_share_of_the_paper_is_clipped_white():
    page = Image.new("RGB", (100, 60), (215, 215, 215))
    page.paste("white", (0, 0, 40, 60))

    result = run_ocr(page, lambda image: (((50, 10), (95, 10), (95, 50), (50, 50)),), _read_hello)

    assert result.warnings == ("glare_detected",)


def test_does_not_call_a_plain_white_page_glare():
    source = Image.new("RGB", (60, 30), "white")

    result = run_ocr(source, lambda image: (((2, 3), (20, 3), (20, 12), (2, 12)),), _read_hello)

    assert result.warnings == ()


def test_warns_to_turn_the_image_when_the_detected_lines_run_sideways():
    source = Image.new("RGB", (60, 100), "white")
    sideways = (((20, 10), (40, 10), (40, 80), (20, 80)),)

    result = run_ocr(source, lambda image: sideways, lambda crops: ["1"] * len(crops))

    assert result.warnings == ("page_rotated",)


def test_dim_text_crops_are_stretched_before_recognition_but_full_contrast_crops_are_kept():
    dim = Image.new("RGB", (80, 40), (84, 84, 84))
    dim.paste((32, 32, 32), (20, 10, 30, 30))
    clean = Image.new("RGB", (80, 40), "white")
    clean.paste("black", (20, 10, 30, 30))
    box = (((10, 5), (70, 5), (70, 35), (10, 35)),)
    seen = []

    for image in (dim, clean):
        run_ocr(image, lambda _: box, lambda crops: seen.extend(crops) or ["A"] * len(crops))

    for crop in seen:
        # The warp adds two pixels of padding, so source (25, 20) lands at (17, 17) in the crop.
        assert (crop.getpixel((17, 17)), crop.getpixel((3, 3))) == ((0, 0, 0), (255, 255, 255))
