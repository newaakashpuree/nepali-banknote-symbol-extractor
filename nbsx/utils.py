"""Shared helpers for the NBSX pipeline."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# Devanagari <-> ASCII digit translation
DEV_DIGITS = "०१२३४५६७८९"
ASCII_DIGITS = "0123456789"
DEV_TO_ASCII = str.maketrans(DEV_DIGITS, ASCII_DIGITS)
ASCII_TO_DEV = str.maketrans(ASCII_DIGITS, DEV_DIGITS)


def devanagari_to_english(s: str) -> str:
    """Convert Devanagari digits to ASCII digits."""
    return s.translate(DEV_TO_ASCII)


def english_to_devanagari(s: str) -> str:
    """Convert ASCII digits to Devanagari digits."""
    return s.translate(ASCII_TO_DEV)


def load_image(source) -> Image.Image:
    """Load a PIL image from a path, URL bytes, PIL image or numpy array."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(source))).convert("RGB")
    if isinstance(source, np.ndarray):
        return Image.fromarray(source).convert("RGB")
    if isinstance(source, (str, os.PathLike)):
        p = Path(source)
        if p.exists():
            return Image.open(p).convert("RGB")
        raise FileNotFoundError(f"Image not found: {p}")
    raise TypeError(f"Unsupported image source: {type(source)}")


def image_to_data_url(img: Image.Image, fmt="JPEG", quality=90) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, fmt, quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/{fmt.lower()};base64,{b64}"


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
