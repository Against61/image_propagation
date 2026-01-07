from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


def load_image(path: str | Path) -> Image.Image:
    """Load an image from disk and convert to RGB."""

    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    return Image.open(image_path).convert("RGB")


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to a float32 numpy array scaled to [0, 1]."""

    return np.asarray(image).astype("float32") / 255.0


def stack_image_batch(images: Iterable[Image.Image]) -> list[Image.Image]:
    """Ensure we have a concrete list when batching images."""

    return list(images)


__all__ = ["load_image", "pil_to_numpy", "stack_image_batch"]
