from io import BytesIO
from typing import Literal

from PIL import Image, ImageOps

DEFAULT_MAX_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_PIXELS = 25_000_000


class ImageDecodeError(ValueError):
    def __init__(
        self,
        code: Literal["image_too_large", "image_too_many_pixels", "unsupported_image_type", "invalid_image"],
        message: str,
    ) -> None:
        super().__init__(message)
        self.code = code


def decode_image(
    data: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Image.Image:
    """Decode a JPEG or PNG into the orientation-normalized RGB source image."""
    if len(data) > max_bytes:
        raise ImageDecodeError("image_too_large", "Image exceeds the byte limit.")

    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ImageDecodeError("unsupported_image_type", "Only JPEG or PNG images are supported.")
            if image.width * image.height > max_pixels:
                raise ImageDecodeError("image_too_many_pixels", "Image exceeds the pixel limit.")

            ImageOps.exif_transpose(image, in_place=True)
            if "transparency" in image.info or "A" in image.getbands():
                # Dropping alpha keeps the stored black of a transparent page and hides black text.
                rgba = image.convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
            return image if image.mode == "RGB" else image.convert("RGB")
    except Image.DecompressionBombError as error:
        raise ImageDecodeError("image_too_many_pixels", "Image exceeds the pixel limit.") from error
    except (OSError, SyntaxError) as error:
        raise ImageDecodeError("invalid_image", "Image is invalid or could not be decoded.") from error
