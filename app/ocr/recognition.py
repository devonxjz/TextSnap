from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image


def load_recognizer(
    checkpoint: Path, *, cpu_threads: int
) -> Callable[[Sequence[Image.Image]], Sequence[str]]:
    """Load VietOCR vgg_seq2seq from local weights and configuration."""
    base_config = checkpoint.with_name("base.yml")
    model_config = checkpoint.with_name("vgg-seq2seq.yml")
    for path in (checkpoint, base_config, model_config):
        if not path.is_file():
            raise FileNotFoundError(path)

    import torch
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor

    torch.set_num_threads(cpu_threads)
    config = Cfg.load_config_from_file(base_config)
    config.update(Cfg.load_config_from_file(model_config))
    config["device"] = "cpu"
    config["weights"] = str(checkpoint)
    config["cnn"]["pretrained"] = False
    predictor = Predictor(config)

    def recognize(crops: Sequence[Image.Image]) -> Sequence[str]:
        with torch.inference_mode():
            return predictor.predict_batch(crops)

    return recognize
