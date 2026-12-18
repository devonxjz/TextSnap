"""Fine-tune the pretrained VietOCR output projection on annotated line crops."""

import argparse
import json
from collections.abc import Sequence
from hashlib import sha256
from itertools import batched
from pathlib import Path
from random import Random
from shutil import copyfile
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from app.image_io import decode_image
from app.ocr.pipeline import _crop_line
from app.ocr.recognition import load_predictor
from scripts.benchmark_ocr import Sample, load_samples
from scripts.metrics import edit_distance, scoring_text

if TYPE_CHECKING:
    from torch import Tensor
    from vietocr.tool.predictor import Predictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ("train", "validation", "test"):
        parser.add_argument(f"--{split}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/vietocr/vgg_seq2seq.pth"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lines-per-page", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lines_per_page) < 1 or not 0 < args.learning_rate < 1:
        parser.error("Epochs, batch size, line limit and learning rate must be positive.")
    try:
        samples = [load_samples(path) for path in (args.train, args.validation, args.test)]
        _check_splits(samples)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    import torch

    torch.manual_seed(31)
    random = Random(31)
    predictor = load_predictor(args.checkpoint, cpu_threads=2)
    predictor.model.eval()
    sets = [_crops(split, set(predictor.vocab.chars), args.lines_per_page, random) for split in samples]
    if not all(sets):
        parser.error("Every split needs at least one supported, labeled crop.")
    train, validation, test = sets
    args.output.mkdir(parents=True, exist_ok=False)
    projection = predictor.model.transformer.decoder.fc_out
    original_projection = {name: tensor.detach().clone() for name, tensor in projection.state_dict().items()}
    train_features = _features(predictor, train)
    validation_features = _features(predictor, validation)
    optimizer = torch.optim.AdamW(projection.parameters(), lr=args.learning_rate)
    best_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_features)
        training = _epoch(projection, train_features, args.batch_size, optimizer)
        with torch.no_grad():
            validating = _epoch(projection, validation_features, args.batch_size)
        history.append({"epoch": epoch, "train": training, "validation": validating})
        print(json.dumps(history[-1]), flush=True)
        if validating["loss"] < best_loss:
            best_loss = validating["loss"]
            best_epoch = epoch
            best_projection = {name: tensor.detach().clone() for name, tensor in projection.state_dict().items()}

    projection.load_state_dict(original_projection)
    baseline = _evaluate(predictor, test)
    projection.load_state_dict(best_projection)
    fine_tuned = _evaluate(predictor, test)
    torch.save(predictor.model.state_dict(), args.output / "vgg_seq2seq.pth")
    for config in ("base.yml", "vgg-seq2seq.yml"):
        copyfile(args.checkpoint.with_name(config), args.output / config)
    report = {
        "seed": 31, "optimizer": "AdamW", "learning_rate": args.learning_rate,
        "batch_size": args.batch_size, "epochs": args.epochs, "lines_per_page_limit": args.lines_per_page,
        "initial_checkpoint": str(args.checkpoint), "best_epoch": best_epoch,
        "splits": dict(zip(("train", "validation", "test"), [
            {"pages": len(pages), "crops": len(crops)} for pages, crops in zip(samples, sets, strict=True)
        ], strict=True)),
        "history": history, "baseline_test": baseline, "fine_tuned_test": fine_tuned,
    }
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"baseline_test": baseline, "fine_tuned_test": fine_tuned}), flush=True)


def _check_splits(splits: Sequence[Sequence[Sample]]) -> None:
    seen: set[bytes] = set()
    for split in splits:
        hashes = {sha256(sample.image.read_bytes()).digest() for sample in split}
        if seen & hashes:
            raise ValueError("Images overlap between train, validation, or test.")
        seen.update(hashes)


def _crops(samples: Sequence[Sample], vocab: set[str], limit: int, random: Random) -> list[tuple[Image.Image, str]]:
    crops = []
    for sample in samples:
        labels = sample.text.splitlines()
        if len(labels) != len(sample.polygons):
            raise ValueError(f"Each crop needs one transcription in {sample.image.name}.")
        valid = [(box, text) for box, label in zip(sample.polygons, labels, strict=True)
                 if 0 < len(text := scoring_text(label)) <= 48 and set(text) <= vocab]
        pixels = np.asarray(decode_image(sample.image.read_bytes()))
        for polygon, text in random.sample(valid, min(limit, len(valid))):
            crops.append((_crop_line(pixels, polygon), text))
    return crops


def _features(predictor: "Predictor", crops: Sequence[tuple[Image.Image, str]]) -> list[tuple["Tensor", "Tensor"]]:
    import torch
    from vietocr.tool.translate import process_input

    settings = predictor.config["dataset"]
    layer = predictor.model.transformer.decoder.fc_out
    features = []
    # Under teacher forcing the frozen decoder activations are independent of the output projection.
    activations = []
    hook = layer.register_forward_pre_hook(lambda _module, inputs: activations.append(inputs[0]))
    try:
        with torch.no_grad():
            for crop, text in crops:
                image = process_input(crop, settings["image_height"], settings["image_min_width"], settings["image_max_width"])
                tokens = torch.tensor(predictor.vocab.encode(text))
                predictor.model(image, tokens[:-1, None], None)
                features.append((torch.cat(activations), tokens[1:]))
                activations.clear()
    finally:
        hook.remove()
    return features


def _epoch(layer, rows, batch_size: int, optimizer=None) -> dict[str, float]:
    import torch
    from torch.nn.functional import cross_entropy

    loss_total = correct = count = 0
    for batch in batched(rows, batch_size):
        features, targets = zip(*batch, strict=True)
        expected = torch.cat(targets)
        logits = layer(torch.cat(features))
        loss = cross_entropy(logits, expected)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        size = expected.numel()
        loss_total += loss.item() * size
        correct += (logits.argmax(dim=1) == expected).sum().item()
        count += size
    return {"loss": loss_total / count, "token_accuracy": correct / count}


def _evaluate(predictor: "Predictor", rows: Sequence[tuple[Image.Image, str]]) -> dict[str, float]:
    import torch

    correct = edits = characters = 0
    with torch.inference_mode():
        for batch in batched(rows, 8):
            crops, labels = zip(*batch, strict=True)
            for text, label in zip(predictor.predict_batch(crops), labels, strict=True):
                predicted = scoring_text(text)
                correct += predicted == label
                edits += edit_distance(label, predicted)
                characters += len(label)
    return {"exact_accuracy": correct / len(rows), "cer": edits / characters}


if __name__ == "__main__":
    main()
