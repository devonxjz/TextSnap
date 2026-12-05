import os
import signal
from asyncio import get_running_loop
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from threading import current_thread, main_thread
from typing import cast

import cv2
from anyio import CapacityLimiter, Lock
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app import api
from app.ocr.detection import load_detector
from app.ocr.pipeline import DEFAULT_CPU_THREADS, DEFAULT_DETECTOR_MAX_SIDE, DEFAULT_RESCAN, run_ocr
from app.ocr.recognition import load_recognizer
from app.ocr.types import OcrResult, RescanMode

PROJECT_DIR = Path(__file__).resolve().parents[1]
WEB_DIR = Path(__file__).with_name("web")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    handlers = {}
    if current_thread() is main_thread():
        handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    # Keep model initialization and all inference on the same CPU worker.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr") as worker:
        try:
            run = await get_running_loop().run_in_executor(worker, _load_pipeline)
        finally:
            # Paddle installs native signal handlers. Restore the server's shutdown handlers.
            for sig, handler in handlers.items():
                if handler is not None:
                    signal.signal(sig, handler)
        app.state.ocr = api.OcrRuntime(
            run=run,
            worker=worker,
            admission=CapacityLimiter(1 + api.MAX_WAITING_REQUESTS),
            inference=Lock(),
        )
        try:
            yield
        finally:
            del app.state.ocr


def _load_pipeline() -> Callable[[Image.Image], OcrResult]:
    weights = PROJECT_DIR / "weights"
    detector_dir = Path(os.environ.get("TEXTSNAP_DETECTOR_DIR", weights / "PP-OCRv5_mobile_det"))
    checkpoint = Path(os.environ.get("TEXTSNAP_CHECKPOINT", weights / "vietocr" / "vgg_seq2seq.pth"))
    cpu_threads = _positive_setting("TEXTSNAP_CPU_THREADS", DEFAULT_CPU_THREADS)
    detector_max_side = _positive_setting("TEXTSNAP_DETECTOR_MAX_SIDE", DEFAULT_DETECTOR_MAX_SIDE)
    rescan = os.environ.get("TEXTSNAP_RESCAN", DEFAULT_RESCAN)
    if rescan not in {"off", "on", "sharpen"}:
        raise ValueError("TEXTSNAP_RESCAN must be off, on, or sharpen.")
    cv2.setNumThreads(cpu_threads)
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    detect = load_detector(detector_dir, cpu_threads=cpu_threads)
    recognize = load_recognizer(checkpoint, cpu_threads=cpu_threads)
    return partial(
        run_ocr, detect=detect, recognize=recognize, detector_max_side=detector_max_side,
        rescan=cast(RescanMode, rescan),
    )


def _positive_setting(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


app = FastAPI(title="TextSnap OCR", lifespan=lifespan)
app.include_router(api.router)
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")


@app.get("/", include_in_schema=False)
async def handle_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
