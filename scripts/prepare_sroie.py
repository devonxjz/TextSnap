"""Recreate the pinned SROIE receipt splits used in the TextSnap report."""

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    selection = json.loads(Path("docs/evidence/sroie-selection.json").read_text())
    dataset = selection["dataset"]
    revision = _read_json(f"https://huggingface.co/api/datasets/{dataset}")["sha"]
    if revision != selection["revision"]:
        parser.error("The public dataset revision changed. Use the archived experiment inputs.")

    rows = {}
    for split in ("train", "test"):
        query = urlencode(dict(dataset=dataset, config="default", split=split, offset=0, length=100))
        rows[split] = {item["row_idx"]: item["row"] for item in
                       _read_json(f"https://datasets-server.huggingface.co/rows?{query}")["rows"]}
    args.output.mkdir(parents=True, exist_ok=False)

    def download(job):
        split, entry = job
        index = entry["row"]
        row = rows["test" if split == "test" else "train"][index]
        with urlopen(row["image"]["src"], timeout=30) as response:
            encoded = response.read()
        if sha256(encoded).hexdigest() != entry["sha256"]:
            raise ValueError(f"Image hash differs for {split} row {index}.")
        with Image.open(BytesIO(encoded)) as image:
            if image.format != "JPEG" or image.size != (entry["width"], entry["height"]):
                raise ValueError(f"Image format or size differs for {split} row {index}.")
        name = f"{split}-{index:03d}.jpg"
        annotation = make_annotation(name, entry["width"], entry["height"], row["words"], row["bboxes"])
        if len(annotation["polygons"]) != entry["boxes"]:
            raise ValueError(f"Annotation count differs for {split} row {index}.")
        (args.output / name).write_bytes(encoded)
        return split, annotation

    with ThreadPoolExecutor(max_workers=6) as pool:
        downloaded = list(pool.map(download, [
            (split, entry) for split, entries in selection["selection"].items() for entry in entries
        ]))
    for split in selection["selection"]:
        annotations = [annotation for group, annotation in downloaded if group == split]
        (args.output / f"{split}.json").write_text(json.dumps(annotations, ensure_ascii=False, indent=2) + "\n")


def make_annotation(name: str, width: int, height: int, words: Sequence[str], boxes: Sequence[Sequence[int]]) -> dict:
    texts = []
    polygons = []
    for word, (left, top, right, bottom) in zip(words, boxes, strict=True):
        left, right = max(left, 0), min(right, width - 1)
        top, bottom = max(top, 0), min(bottom, height - 1)
        text = " ".join(word.split())
        if text and right > left and bottom > top:
            texts.append(text)
            polygons.append([(left, top), (right, top), (right, bottom), (left, bottom)])
    return dict(image=name, language="en", condition="scanned_receipt", text="\n".join(texts), polygons=polygons)


def _read_json(url: str):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


if __name__ == "__main__":
    main()
