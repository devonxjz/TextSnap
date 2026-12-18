import json
import subprocess
import sys


def test_training_rejects_the_same_image_in_multiple_splits(tmp_path):
    manifest = tmp_path / "split.json"
    (tmp_path / "image.png").write_bytes(b"same source")
    manifest.write_text(json.dumps([{
        "image": "image.png", "language": "en", "text": "Text",
        "polygons": [[[0, 0], [30, 0], [30, 12], [0, 12]]],
    }]))
    output = tmp_path / "run"
    result = subprocess.run([
        sys.executable, "-m", "scripts.train_recognizer", "--train", str(manifest),
        "--validation", str(manifest), "--test", str(manifest), "--output", str(output),
    ], capture_output=True, text=True)

    assert result.returncode != 0
    assert "Images overlap between train, validation, or test" in result.stderr
    assert not output.exists()
