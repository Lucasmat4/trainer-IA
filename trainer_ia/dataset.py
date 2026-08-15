"""Dataset discovery and splitting helpers."""

from __future__ import annotations

import os
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def list_categories(root: str, exclude: Sequence[str] = ()) -> List[str]:
    """Return the sorted category directories directly under ``root``.

    ``exclude`` holds category names (not paths) to drop, e.g. ``["airplanes"]``.
    """
    excluded = set(exclude)
    entries = sorted(
        os.path.join(root, name)
        for name in os.listdir(root)
        if name not in excluded and os.path.isdir(os.path.join(root, name))
    )
    return entries


def find_images(
    directory: str, extensions: Sequence[str] = IMAGE_EXTENSIONS
) -> List[str]:
    """Return the sorted image paths found recursively under ``directory``."""
    allowed = {ext.lower() for ext in extensions}
    paths = [
        os.path.join(dirpath, filename)
        for dirpath, _, filenames in os.walk(directory)
        for filename in filenames
        if os.path.splitext(filename)[1].lower() in allowed
    ]
    return sorted(paths)


def load_dataset(
    categories: Sequence[str],
    loader: Callable[[str], np.ndarray],
    extensions: Sequence[str] = IMAGE_EXTENSIONS,
) -> List[Dict[str, Any]]:
    """Build ``[{"x": array, "y": class_index}, ...]`` for every image found.

    ``loader`` maps an image path to its input array; the class index is the
    position of the owning category in ``categories``.
    """
    data: List[Dict[str, Any]] = []
    for index, category in enumerate(categories):
        for path in find_images(category, extensions):
            data.append({"x": np.asarray(loader(path)), "y": index})
    return data


def split_dataset(
    data: Sequence[Any],
    train_split: float = 0.7,
    val_split: float = 0.15,
    shuffle: bool = False,
    rng: Optional[random.Random] = None,
) -> Tuple[List[Any], List[Any], List[Any]]:
    """Split ``data`` into train/validation/test lists.

    The test set receives whatever is left over, so the three fractions always
    add up to the full dataset.
    """
    if train_split < 0 or val_split < 0:
        raise ValueError("splits must be non-negative")
    if train_split + val_split > 1:
        raise ValueError("train_split + val_split must not exceed 1")

    items = list(data)
    if shuffle:
        (rng or random).shuffle(items)

    idx_val = int(train_split * len(items))
    idx_test = int((train_split + val_split) * len(items))
    return items[:idx_val], items[idx_val:idx_test], items[idx_test:]


def separate_labels(samples: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, List[int]]:
    """Split ``[{"x": ..., "y": ...}]`` samples into an array of inputs and labels."""
    xs = np.array([sample["x"] for sample in samples])
    ys = [sample["y"] for sample in samples]
    return xs, ys
