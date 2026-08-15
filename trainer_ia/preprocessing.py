"""Image and label pre-processing used before feeding the networks."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from PIL import Image

# Channel means of ImageNet in BGR order, as used by the VGG family.
IMAGENET_MEAN_BGR = (103.939, 116.779, 123.68)


def preprocess_input(x: np.ndarray) -> np.ndarray:
    """Convert RGB images to zero-centered BGR, as VGG16 expects."""
    out = np.asarray(x, dtype="float32")
    if out.shape[-1] != 3:
        raise ValueError(f"expected 3 channels, got shape {out.shape}")
    out = out[..., ::-1]
    return out - np.array(IMAGENET_MEAN_BGR, dtype="float32")


def load_image(
    path: str, target_size: Tuple[int, int] = (224, 224)
) -> Tuple[Image.Image, np.ndarray]:
    """Load an image and return it alongside its batched input vector."""
    img = Image.open(path).convert("RGB").resize(target_size)
    x = np.expand_dims(np.asarray(img, dtype="float32"), axis=0)
    return img, preprocess_input(x)


def normalize(x: np.ndarray, scale: float = 255.0) -> np.ndarray:
    """Return ``x`` as float32 scaled down by ``scale``."""
    if scale == 0:
        raise ValueError("scale must be non-zero")
    return np.asarray(x).astype("float32") / scale


def to_categorical(labels: Sequence[int], num_classes: int) -> np.ndarray:
    """One-hot encode integer ``labels`` into a ``(len(labels), num_classes)`` array."""
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    indices = np.asarray(labels, dtype="int64").ravel()
    if indices.size and (indices.min() < 0 or indices.max() >= num_classes):
        raise ValueError("labels must be in [0, num_classes)")
    out = np.zeros((indices.size, num_classes), dtype="float32")
    out[np.arange(indices.size), indices] = 1.0
    return out
