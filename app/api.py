import logging
from asyncio import get_running_loop
from base64 import b64encode
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from dataclasses import dataclass
from io import BytesIO
from time import perf_counter

from anyio import CapacityLimiter, Lock, WouldBlock
from fastapi import APIRouter, HTTPException, Request
from PIL import Image
from pydantic import BaseModel
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from app.image_io import DEFAULT_MAX_BYTES, DEFAULT_MAX_PIXELS, ImageDecodeError, decode_image
from app.ocr.types import OcrLine, OcrResult, Preprocessing

MAX_WAITING_REQUESTS = 2
MULTIPART_OVERHEAD_BYTES = 64 * 1024
PREVIEW_MAX_SIDE = 640
IMAGE_ERROR_STATUS = {
    "image_too_large": 413,
    "image_too_many_pixels": 413,
    "unsupported_image_type": 415,
    "invalid_image": 400,
}

router = APIRouter()
logger = logging.getLogger("uvicorn.error.textsnap")


@dataclass(frozen=True, slots=True)
class OcrRuntime:
    run: Callable[[Image.Image], OcrResult]
    worker: ThreadPoolExecutor
    admission: CapacityLimiter
    inference: Lock


class ImageSize(BaseModel):
    width: int
    height: int


class ImageHistograms(BaseModel):
    before: tuple[int, ...]
    after: tuple[int, ...]


class OcrResponse(BaseModel):
    text: str
    lines: tuple[OcrLine, ...]
    image_size: ImageSize
    preprocessing: Preprocessing
    timings_ms: dict[str, float]
    warnings: tuple[str, ...]
    preview: str | None = None
    histograms: ImageHistograms | None = None


@router.post(
    "/ocr",
    response_model_exclude_none=True,
    openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object",
        "required": ["file"],
        "properties": {"file": {"type": "string", "format": "binary"}, "preview": {"type": "boolean"}},
    }}}}},
)
async def handle_ocr(request: Request) -> OcrResponse:
    runtime: OcrRuntime = request.app.state.ocr
    try:
        runtime.admission.acquire_nowait()
    except WouldBlock as error:
        raise HTTPException(
            503, detail={"code": "ocr_busy", "message": "OCR is busy. Please try again shortly."},
            headers={"Retry-After": "1"},
        ) from error

    try:
        image_data, preview = await _read_upload(request)
        queued_at = perf_counter()
        async with runtime.inference:
            queue_wait_ms = (perf_counter() - queued_at) * 1000
            return await get_running_loop().run_in_executor(
                runtime.worker, _process_image, runtime.run, image_data, preview, queue_wait_ms,
            )
    except ImageDecodeError as error:
        raise _error(IMAGE_ERROR_STATUS[error.code], error.code, str(error)) from error
    finally:
        runtime.admission.release()


async def _read_upload(request: Request) -> tuple[bytes, bool]:
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "multipart/form-data":
        raise _error(415, "unsupported_request_type", "Send a multipart/form-data request.")

    request_limit = DEFAULT_MAX_BYTES + MULTIPART_OVERHEAD_BYTES
    declared_size = request.headers.get("content-length")
    if declared_size is not None:
        try:
            size = int(declared_size)
        except ValueError as error:
            raise _error(400, "invalid_content_length", "Invalid Content-Length.") from error
        if size < 0:
            raise _error(400, "invalid_content_length", "Invalid Content-Length.")
        if size > request_limit:
            raise _error(413, "request_too_large", "Multipart request exceeds the byte limit.")

    try:
        parser = UploadParser(request, request_limit)
        async with aclosing(parser.stream):
            form = await parser.parse()
    except MultiPartException as error:
        raise _error(400, "invalid_multipart", "Invalid multipart upload.") from error
    except ClientDisconnect as error:
        raise _error(400, "upload_interrupted", "Upload was interrupted.") from error

    try:
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise _error(422, "missing_file", 'Attach a JPEG or PNG in the "file" field.')
        preview = form.get("preview", "false")
        if preview not in ("true", "false"):
            raise _error(422, "invalid_preview", 'The "preview" field must be true or false.')
        if upload.size is not None and upload.size > DEFAULT_MAX_BYTES:
            raise _error(413, "image_too_large", "Image exceeds the byte limit.")
        return await upload.read(DEFAULT_MAX_BYTES + 1), preview == "true"
    finally:
        await form.close()


class UploadParser(MultiPartParser):
    def __init__(self, request: Request, limit: int) -> None:
        self.completed = False
        super().__init__(
            request.headers, self._limited_stream(request, limit),
            max_files=1, max_fields=1, max_part_size=32,
        )

    def on_end(self) -> None:
        self.completed = True

    async def _limited_stream(self, request: Request, limit: int) -> AsyncGenerator[bytes, None]:
        received = 0
        async with aclosing(request.stream()) as stream:
            async for chunk in stream:
                received += len(chunk)
                if received > limit:
                    raise _error(413, "request_too_large", "Multipart request exceeds the byte limit.")
                yield chunk
        # python-multipart does not require a closing boundary in finalize().
        if not self.completed:
            raise MultiPartException("Missing closing multipart boundary.")


def _process_image(
    run: Callable[[Image.Image], OcrResult],
    data: bytes,
    include_preview: bool,
    queue_wait_ms: float,
) -> OcrResponse:
    source = decode_image(data, max_bytes=DEFAULT_MAX_BYTES, max_pixels=DEFAULT_MAX_PIXELS)
    try:
        result = run(source)
        preview = None
        histograms = None
        if include_preview:
            preview = _make_preview(result.detector_image)
            histograms = ImageHistograms(
                before=result.input_histogram,
                after=tuple(result.detector_image.convert("L").histogram()),
            )
    except Exception as error:
        logger.error("OCR status=failed width=%d height=%d", source.width, source.height)
        raise _error(500, "ocr_failed", "OCR failed to process the image.") from error

    width, height = result.image_size
    logger.info(
        "OCR status=ok branch=%s width=%d height=%d queue_ms=%.1f ocr_ms=%.1f",
        result.preprocessing.method, width, height, queue_wait_ms, result.timings_ms.total,
    )
    return OcrResponse(
        text=result.text,
        lines=result.lines,
        image_size=ImageSize(width=width, height=height),
        preprocessing=result.preprocessing,
        timings_ms={"queue_wait": queue_wait_ms, **result.timings_ms.measured()},
        warnings=result.warnings,
        preview=preview,
        histograms=histograms,
    )


def _make_preview(image: Image.Image) -> str:
    if max(image.size) > PREVIEW_MAX_SIDE:
        image = image.copy()
        image.thumbnail((PREVIEW_MAX_SIDE, PREVIEW_MAX_SIDE))
    encoded = BytesIO()
    image.save(encoded, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + b64encode(encoded.getvalue()).decode("ascii")


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"code": code, "message": message})
