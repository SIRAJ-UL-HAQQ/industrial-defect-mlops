"""Pure NumPy + Pillow image preprocessing shared by serving, evaluation, and quantization."""

from __future__ import annotations

import numpy as np
from PIL import Image

IMAGENET_MEAN: np.ndarray = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD: np.ndarray = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_pil_to_chw(image: Image.Image, img_size: int) -> np.ndarray:
    """Convert a PIL image to an ImageNet-normalized float32 CHW NumPy array."""
    rgb = image.convert("RGB").resize((img_size, img_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    normalized = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return np.ascontiguousarray(chw, dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities along the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)
