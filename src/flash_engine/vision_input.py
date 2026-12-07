"""Image input for the Qwen4 engine (OpenAI `image_url` content parts -> Qwen4 vision tower).

Requests that carry images take a dedicated path in the scheduler: one prefill chunk with the image rows
spliced into the token embeddings, no prefix cache (every image renders to the same `<|image_pad|>` ids, so a
token-hash cache would mix images up), no speculative decode, and solo (B=1) decode so the Qwen4 position
state (MRoPE deltas after the image) is carried by the normal B=1 forward.
Text-only requests are untouched.
"""
from __future__ import annotations

import base64
import binascii
import io
import math
from typing import Any, Sequence

import numpy as np

IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
IMAGE_PAD_ID = 248056
MAX_IMAGES = 8
MAX_IMAGE_BYTES = 12 * 1024 * 1024
# Long edge cap: the phone sends <= 1568 px; this keeps one image under ~2.5k vision tokens.
MAX_PIXELS = 1600 * 1600
MIN_PIXELS = 65536


class ImageInputError(ValueError):
    pass


def _part_image_url(part: Any) -> str | None:
    if not isinstance(part, dict):
        return None
    t = part.get("type")
    if t == "image_url":
        iu = part.get("image_url")
        if isinstance(iu, dict):
            return iu.get("url") if isinstance(iu.get("url"), str) else None
        return iu if isinstance(iu, str) else None
    if t in ("input_image", "image"):
        u = part.get("image_url") or part.get("url")
        if isinstance(u, dict):
            u = u.get("url")
        return u if isinstance(u, str) else None
    return None


def has_images(messages: Sequence[Any]) -> bool:
    for m in messages:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list) and any(_part_image_url(p) is not None for p in c):
            return True
    return False


def decode_data_url(url: str) -> np.ndarray:
    """`data:image/...;base64,...` -> HxWx3 uint8 RGB."""
    from PIL import Image

    if not url.startswith("data:"):
        raise ImageInputError("only data: image URLs are accepted (no remote fetches)")
    head, _, payload = url.partition(",")
    if ";base64" not in head:
        raise ImageInputError("image data URL must be base64")
    if len(payload) * 3 // 4 > MAX_IMAGE_BYTES:
        raise ImageInputError("image is larger than 12 MB")
    try:
        raw = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as e:
        raise ImageInputError(f"bad base64 image: {e}") from e
    try:
        img = Image.open(io.BytesIO(raw))
        img = img.convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise ImageInputError(f"unreadable image: {type(e).__name__}") from e
    return np.asarray(img, dtype=np.uint8)


def extract_images(messages: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Replace every image part with a text placeholder (in order) and decode the images."""
    out: list[dict[str, Any]] = []
    images: list[np.ndarray] = []
    for m in messages:
        c = m.get("content") if isinstance(m, dict) else None
        if not isinstance(c, list):
            out.append(m)
            continue
        parts: list[dict[str, Any]] = []
        for p in c:
            url = _part_image_url(p)
            if url is not None:
                if len(images) >= MAX_IMAGES:
                    raise ImageInputError(f"at most {MAX_IMAGES} images per request")
                images.append(decode_data_url(url))
                parts.append({"type": "text", "text": IMAGE_PLACEHOLDER})
            else:
                parts.append(p)
        out.append(dict(m, content=parts))
    return out, images


def smart_resize(height: int, width: int, *, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    if max(height, width) / max(1, min(height, width)) > 200:
        raise ImageInputError("image aspect ratio must be <= 200")
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def preprocess_image(image: np.ndarray, *, patch_size: int = 16, merge_size: int = 2):
    """Same math as qwen4.processor.ImageProcessor (Qwen2VL fast processor config), capped at MAX_PIXELS."""
    from PIL import Image

    factor = patch_size * merge_size
    height, width = smart_resize(image.shape[0], image.shape[1], factor=factor,
                                 min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    img = Image.fromarray(image).resize((width, height), resample=Image.Resampling.BICUBIC)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - 0.5) / 0.5
    # Stay on numpy until the scheduler thread builds mx.arrays (MLX streams are thread-local).
    return x.transpose(2, 0, 1), (height // factor) * (width // factor)


def expand_image_tokens(tokens: Sequence[int], images: Sequence[np.ndarray], *,
                        image_token_id: int = IMAGE_PAD_ID) -> tuple[list[int], list[Any]]:
    """Expand each single `<|image_pad|>` id into the image's vision-token count; returns (ids, pixel_values)."""
    idx = [i for i, t in enumerate(tokens) if int(t) == image_token_id]
    if len(idx) != len(images):
        raise ImageInputError(f"prompt has {len(idx)} image markers for {len(images)} images")
    out: list[int] = []
    pixel_values = []
    prev = 0
    for pos, image in zip(idx, images):
        pixels, n = preprocess_image(image)
        out.extend(int(t) for t in tokens[prev:pos])
        out.extend([image_token_id] * n)
        pixel_values.append(pixels)
        prev = pos + 1
    out.extend(int(t) for t in tokens[prev:])
    return out, pixel_values
