from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import api, main


@pytest.fixture
def client(monkeypatch):
    def detect(image):
        if image.getpixel((0, 0))[0] > 250:
            return ()
        return (((2, 3), (20, 3), (20, 12), (2, 12)),)

    monkeypatch.setattr(main, "load_detector", lambda *args, **kwargs: detect)
    monkeypatch.setattr(
        main, "load_recognizer", lambda *args, **kwargs: lambda crops: ["Tiếng Việt"] * len(crops)
    )
    with TestClient(main.app) as test_client:
        yield test_client


def test_ocr_returns_text_and_source_coordinates_after_exif_rotation(client):
    response = client.post("/ocr", files={"file": ("rotated.jpg", _image("JPEG", color="silver", orientation=6))})

    assert response.status_code == 200
    result = response.json()
    assert result.keys() == {"text", "lines", "image_size", "preprocessing", "timings_ms", "warnings"}
    assert result["text"] == "Tiếng Việt"
    assert result["lines"] == [{"text": "Tiếng Việt", "polygon": [[2, 3], [20, 3], [20, 12], [2, 12]]}]
    assert result["image_size"] == {"width": 30, "height": 60}
    assert result["preprocessing"] == {"method": "original", "perspective_corrected": False}
    assert result["warnings"] == []
    timings = result["timings_ms"]
    assert timings.keys() == {
        "queue_wait", "preprocessing", "detection", "cropping", "recognition", "assembly", "total"
    }
    assert all(isinstance(time, (int, float)) and time >= 0 for time in timings.values())
    assert timings["total"] >= timings["recognition"]


@pytest.mark.parametrize(
    ("request_data", "status", "error"),
    [
        ({"json": {}}, 415, "unsupported_request_type"),
        ({"files": {"other": ("page.png", b"data")}}, 422, "missing_file"),
        ({"files": {"file": ("page.png", b"damaged")}}, 400, "invalid_image"),
        ({"files": {"file": ("page.png", b"data")}, "data": {"preview": "sometimes"}},
         422, "invalid_preview"),
        ({"headers": {"Content-Type": "multipart/form-data"}, "content": b"bad"},
         400, "invalid_multipart"),
    ],
)
def test_ocr_rejects_bad_uploads(client, request_data, status, error):
    response = client.post("/ocr", **request_data)

    assert response.status_code == status
    assert response.json()["detail"]["code"] == error


def test_ocr_checks_file_content_instead_of_mime_or_filename(client):
    invalid = client.post("/ocr", files={"file": ("page.png", _image("GIF"), "image/png")})
    valid = client.post("/ocr", files={"file": ("wrong.txt", _image(), "text/plain")})

    assert invalid.status_code == 415
    assert invalid.json()["detail"]["code"] == "unsupported_image_type"
    assert valid.status_code == 200


def test_ocr_enforces_image_bytes_and_pixels(client, monkeypatch):
    monkeypatch.setattr(api, "DEFAULT_MAX_PIXELS", 2000)
    at_limit = _image()
    monkeypatch.setattr(api, "DEFAULT_MAX_BYTES", len(at_limit))

    too_big = client.post("/ocr", files={"file": ("page.png", at_limit + b".")})
    accepted = client.post("/ocr", files={"file": ("page.png", at_limit)})
    monkeypatch.setattr(api, "DEFAULT_MAX_BYTES", 256)
    too_many_pixels = client.post("/ocr", files={"file": ("page.png", _image(size=(60, 40)))})

    assert (too_big.status_code, too_big.json()["detail"]["code"]) == (413, "image_too_large")
    assert accepted.status_code == 200
    assert (too_many_pixels.status_code, too_many_pixels.json()["detail"]["code"]) == (
        413, "image_too_many_pixels"
    )


@pytest.mark.parametrize("chunked", [False, True])
def test_ocr_rejects_oversize_request_with_or_without_content_length(client, monkeypatch, chunked):
    monkeypatch.setattr(api, "DEFAULT_MAX_BYTES", 1024)
    head = b'--test\r\nContent-Disposition: form-data; name="file"; filename="page.png"\r\n\r\n'
    chunks = [head, b"x" * 65_536, b"x" * 2048, b"\r\n--test--\r\n"]
    response = client.post(
        "/ocr",
        headers={"Content-Type": "multipart/form-data; boundary=test"},
        content=iter(chunks) if chunked else b"".join(chunks),
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "request_too_large"


def test_ocr_rejects_truncated_form_even_when_first_file_is_complete(client):
    body = (
        b'--test\r\nContent-Disposition: form-data; name="file"; filename="page.png"\r\n\r\n'
        + _image()
        + b'\r\n--test\r\nContent-Disposition: form-data; name="preview"\r\n\r\ntrue'
    )
    response = client.post(
        "/ocr", headers={"Content-Type": "multipart/form-data; boundary=test"}, content=body
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "invalid_multipart"


def test_ocr_restores_capacity_after_rejecting_upload(client):
    for _ in range(4):
        assert client.post("/ocr", files={"file": ("page.png", b"bad")}).status_code == 400
    assert client.post("/ocr", files={"file": ("page.png", _image())}).status_code == 200


def test_ocr_preview_uses_normalized_orientation_and_preserves_source_size(client):
    response = client.post(
        "/ocr", data={"preview": "true"},
        files={"file": ("page.jpg", _image("JPEG", size=(1000, 500), orientation=6))},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["image_size"] == {"width": 500, "height": 1000}
    prefix, encoded = result["preview"].split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    with Image.open(BytesIO(b64decode(encoded))) as preview:
        assert preview.size == (320, 640)
        assert preview.getexif().get(274) is None


def test_ocr_preview_shows_logarithmic_enhancement_and_matching_histograms(client):
    response = client.post(
        "/ocr", data={"preview": "true"},
        files={"file": ("dark.png", _image(color=(32, 32, 32)))},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["preprocessing"]["method"] == "log"
    _, encoded = result["preview"].split(",", 1)
    with Image.open(BytesIO(b64decode(encoded))) as preview:
        assert preview.getpixel((0, 0)) == (84, 84, 84)
    before, after = result["histograms"]["before"], result["histograms"]["after"]
    assert len(before) == len(after) == 256
    assert sum(before) == before[32] == 1800
    assert sum(after) == after[84] == 1800


def test_ocr_blank_page_returns_success_with_warning(client):
    response = client.post(
        "/ocr", files={"file": ("blank.png", _image(color="white"))}, data={"preview": "false"},
    )

    assert response.status_code == 200
    result = response.json()
    assert (result["text"], result["lines"], result["warnings"]) == ("", [], ["no_text_detected"])
    assert "preview" not in result
    assert "histograms" not in result


def test_static_route_only_serves_web_assets(client):
    assert client.get("/").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    for path in ("weights/vietocr/vgg_seq2seq.pth", "dataset/img_1.jpg", "data/sprint1_baseline/01.png"):
        assert client.get(f"/{path}").status_code == 404
        assert client.get(f"/static/{path}").status_code == 404


def test_models_load_once_and_share_startup_cpu_settings(monkeypatch):
    loaded = []
    detector_sizes = []

    def load_detector(path, *, cpu_threads):
        loaded.append(("detector", cpu_threads))

        def detect(image):
            detector_sizes.append(image.size)
            return ()

        return detect

    def load_recognizer(path, *, cpu_threads):
        loaded.append(("recognizer", cpu_threads))
        return lambda crops: []

    monkeypatch.setenv("TEXTSNAP_CPU_THREADS", "1")
    monkeypatch.setenv("TEXTSNAP_DETECTOR_MAX_SIDE", "32")
    monkeypatch.setattr(main, "load_detector", load_detector)
    monkeypatch.setattr(main, "load_recognizer", load_recognizer)

    with TestClient(main.app) as test_client:
        for _ in range(2):
            assert test_client.post("/ocr", files={"file": ("page.png", _image())}).status_code == 200

    assert loaded == [("detector", 1), ("recognizer", 1)]
    assert detector_sizes == [(32, 16), (32, 16)]


@pytest.mark.parametrize("name", ["TEXTSNAP_CPU_THREADS", "TEXTSNAP_DETECTOR_MAX_SIDE", "TEXTSNAP_RESCAN"])
def test_invalid_startup_cpu_settings_fail_before_loading_models(monkeypatch, name):
    def reject_load(*args, **kwargs):
        pytest.fail("Invalid startup settings reached model loading.")

    monkeypatch.setenv(name, "0")
    monkeypatch.setattr(main, "load_detector", reject_load)
    with pytest.raises(ValueError, match=name), TestClient(main.app):
        pass


def test_ocr_limits_parallel_inference_and_rejects_requests_when_full(monkeypatch):
    class BusyDetector:
        def __init__(self):
            self.active = Event()
            self.release = Event()
            self.overlap = Event()

        def __call__(self, image):
            if self.active.is_set() and not self.release.is_set():
                self.overlap.set()
            self.active.set()
            assert self.release.wait(5)
            return ()

    busy = BusyDetector()
    monkeypatch.setattr(api, "MAX_WAITING_REQUESTS", 1)
    monkeypatch.setattr(main, "load_detector", lambda *args, **kwargs: busy)
    monkeypatch.setattr(main, "load_recognizer", lambda *args, **kwargs: lambda crops: [])

    upload_started = Event()

    def queued_form():
        upload_started.set()
        yield (
            b'--queue\r\nContent-Disposition: form-data; name="file"; filename="page.png"\r\n\r\n'
            + _image()
            + b"\r\n--queue--\r\n"
        )

    with TestClient(main.app) as test_client, ThreadPoolExecutor(max_workers=2) as worker:
        first = worker.submit(test_client.post, "/ocr", files={"file": ("page.png", _image())})
        try:
            assert busy.active.wait(5)
            queued = worker.submit(
                test_client.post, "/ocr", content=queued_form(),
                headers={"Content-Type": "multipart/form-data; boundary=queue"},
            )
            assert upload_started.wait(5)
            excess = test_client.post("/ocr", files={"file": ("page.png", _image())})
            assert excess.status_code == 503
            assert excess.json()["detail"]["code"] == "ocr_busy"
            assert excess.headers["retry-after"] == "1"
            assert not queued.done()
            assert not busy.overlap.is_set()
        finally:
            busy.release.set()
        assert first.result(timeout=5).status_code == 200
        waited = queued.result(timeout=5)
        assert waited.status_code == 200
        assert waited.json()["timings_ms"]["queue_wait"] > 0
        assert test_client.post("/ocr", files={"file": ("page.png", _image())}).status_code == 200


def _image(format="PNG", *, size=(60, 30), color="navy", orientation=None):
    image = Image.new("RGB", size, color)
    encoded = BytesIO()
    if orientation is not None:
        exif = image.getexif()
        exif[274] = orientation
        image.save(encoded, format=format, exif=exif)
    else:
        image.save(encoded, format=format)
    return encoded.getvalue()
