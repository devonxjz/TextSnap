import os
import socket
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

import httpx
import pytest

from app.image_io import decode_image
from app.ocr.detection import load_detector
from app.ocr.pipeline import run_ocr
from app.ocr.recognition import load_recognizer


def test_mini_games_matches_all_43_lines():
    image_path = os.environ.get("TEXTSNAP_MINI_GAMES_IMAGE")
    if not image_path:
        pytest.skip("Set TEXTSNAP_MINI_GAMES_IMAGE to the original Mini Games screenshot.")

    expected = """TutorAI
Tìm kiếm trang, bài luyện, công cụ...
Tiếng Việt
Đăng nhập
Đăng ký
Trợ lý luyện IELTS

Mini Games
Mini Games
Tổng quan
Bảng điều khiển
Kiểm tra nhanh
Lộ trình
Lộ trình học
Luyện IELTS
Luyện đề Cambridge
Luyện nghe
Luyện viết
Luyện nói
Hỗ trợ
Góp ý cho TutorAI
BẢN DÙNG THỬ MIỄN PHÍ
Chơi Mini Games ngay, không cần đăng
nhập. Muốn lộ trình IELTS rõ ràng và luyện
Viết, Nói cùng AI? So sánh gói Học viên
Pro.
Xem bảng giá ngay

Mini Games
Ghép đôi trí nhớ
Chuỗi 0 ngày
Tổng XP 0
Chưa xếp hạng

Cài đặt ván chơi
Độ khó
Dễ
Số cặp
10 cặp
Thời gian gợi ý
90 giây
Chủ đề: education. Điểm do máy chủ tính lại khi hoàn thành (thưởng thời gian, phạt lượt).
Bắt đầu chơi

MẸO NHỎ
Ghi nhớ vị trí các thẻ để tìm
các cặp nhanh hơn nhé!"""

    from app.main import _load_pipeline

    result = _load_pipeline()(decode_image(Path(image_path).read_bytes()))
    expected_lines = [line for line in expected.splitlines() if line]
    assert len(result.lines) == len(expected_lines) == 43
    mismatches = [
        (number, line.text, reference)
        for number, (line, reference) in enumerate(zip(result.lines, expected_lines, strict=True), 1)
        if line.text != reference
    ]
    assert not mismatches, f"{43 - len(mismatches)}/43 correct: {mismatches}"
    assert result.text == expected


def test_local_cpu_checkpoints_detect_and_read_a_page(monkeypatch):
    detector_dir = Path("weights/PP-OCRv5_mobile_det")
    checkpoint = Path("weights/vietocr/vgg_seq2seq.pth")
    sample = Path("data/sprint1_baseline/01.png")
    if not (detector_dir.is_dir() and checkpoint.is_file() and sample.is_file()):
        pytest.skip("Sprint 1 integration uses the local checkpoints and labeled pages.")
    monkeypatch.setenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    pytest.importorskip("paddleocr", exc_type=ModuleNotFoundError)
    pytest.importorskip("vietocr", exc_type=ModuleNotFoundError)

    source = decode_image(sample.read_bytes())
    detect = load_detector(detector_dir, cpu_threads=2)
    recognize = load_recognizer(checkpoint, cpu_threads=2)

    result = run_ocr(source, detect, recognize, detector_max_side=960)

    assert len(result.lines) >= 3
    assert "Nguyễn Văn An" in result.text
    assert result.image_size == source.size


def test_demo_image_preserves_the_space_in_delivery_note():
    if not Path("weights/vietocr/vgg_seq2seq.pth").is_file():
        pytest.skip("The demo image integration uses the local checkpoints.")
    pytest.importorskip("paddleocr", exc_type=ModuleNotFoundError)
    pytest.importorskip("vietocr", exc_type=ModuleNotFoundError)

    from app.main import _load_pipeline

    source = decode_image(Path("app/web/static/sample.jpg").read_bytes())
    result = _load_pipeline()(source)

    assert {"Delivery note", "Nguyễn Văn An"} <= {line.text for line in result.lines}


@pytest.mark.skipif(os.name != "posix", reason="Uvicorn test passes a socket and sends SIGTERM.")
def test_uvicorn_shuts_down_gracefully_with_cpu_checkpoints():
    if not Path("weights/vietocr/vgg_seq2seq.pth").is_file():
        pytest.skip("The server integration uses local checkpoints.")
    pytest.importorskip("paddleocr", exc_type=ModuleNotFoundError)
    pytest.importorskip("vietocr", exc_type=ModuleNotFoundError)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/"
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--fd", str(listener.fileno()),
             "--workers", "1", "--no-access-log"],
            pass_fds=(listener.fileno(),),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            deadline = monotonic() + 45
            with httpx.Client(timeout=1, trust_env=False) as client:
                while monotonic() < deadline and server.poll() is None:
                    try:
                        if client.get(url).status_code == 200:
                            break
                    except httpx.TransportError:
                        sleep(0.1)
                else:
                    pytest.fail("Uvicorn did not become ready.")

            server.terminate()
            output, _ = server.communicate(timeout=15)
            assert "Application shutdown complete" in output
        finally:
            if server.poll() is None:
                server.kill()
                server.communicate(timeout=5)
