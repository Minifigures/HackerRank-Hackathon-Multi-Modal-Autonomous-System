"""Deterministic per-image pre-screen (no model call).

Provides objective, non-hallucinatable signals that corroborate the VLM's quality
flags and pin down image cost:
  - resize to <= MAX_IMAGE_EDGE (vision token cap)
  - blur via Laplacian variance
  - brightness / glare via luma statistics
  - format/mode heuristics as a weak screenshot signal
The VLM remains the primary detector for watermark / stock / manipulation, which it
reads directly (e.g., it catches a "Vecteezy" watermark); pre-screen only flags the
objective optics. Thresholds are calibrated against the actual dataset images.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from config import (BLUR_VAR_THRESHOLD, GLARE_BRIGHT_FRACTION, GLARE_MEAN,
                    LOW_LIGHT_MEAN, MAX_IMAGE_EDGE)

_LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


@dataclass
class ImageScreen:
    image_id: str
    path: str
    width: int
    height: int
    blur_var: float
    brightness: float
    bright_fraction: float
    mode: str
    fmt: str
    flags: List[str] = field(default_factory=list)  # candidate quality flags


def _laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the Laplacian (focus measure). Higher = sharper."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return float("inf")  # too small to judge; treat as not-blurry
    out = (
        _LAPLACIAN[0, 1] * gray[:-2, 1:-1]
        + _LAPLACIAN[1, 0] * gray[1:-1, :-2]
        + _LAPLACIAN[1, 1] * gray[1:-1, 1:-1]
        + _LAPLACIAN[1, 2] * gray[1:-1, 2:]
        + _LAPLACIAN[2, 1] * gray[2:, 1:-1]
    )
    return float(out.var())


def screen_image(path: str | Path) -> ImageScreen:
    path = str(path)
    image_id = Path(path).stem
    with Image.open(path) as im:
        fmt = (im.format or "").upper()
        mode = im.mode
        rgb = im.convert("RGB")
        w, h = rgb.size
        # resize for analysis cost (and as the size we'd send to the VLM)
        scale = min(1.0, MAX_IMAGE_EDGE / max(w, h))
        if scale < 1.0:
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        arr = np.asarray(rgb, dtype=np.float64)
    gray = arr @ np.array([0.299, 0.587, 0.114])
    blur_var = _laplacian_variance(gray)
    brightness = float(gray.mean())
    bright_fraction = float((gray > 235).mean())

    flags: List[str] = []
    if blur_var < BLUR_VAR_THRESHOLD:
        flags.append("blurry_image")
    if brightness < LOW_LIGHT_MEAN or brightness > GLARE_MEAN or bright_fraction > GLARE_BRIGHT_FRACTION:
        flags.append("low_light_or_glare")

    return ImageScreen(
        image_id=image_id, path=path, width=w, height=h, blur_var=round(blur_var, 1),
        brightness=round(brightness, 1), bright_fraction=round(bright_fraction, 3),
        mode=mode, fmt=fmt, flags=flags,
    )


def screen_images(paths: List[str]) -> List[ImageScreen]:
    out = []
    for p in paths:
        try:
            out.append(screen_image(p))
        except Exception as exc:  # unreadable image is itself a quality signal
            out.append(ImageScreen(image_id=Path(p).stem, path=str(p), width=0, height=0,
                                   blur_var=0.0, brightness=0.0, bright_fraction=0.0,
                                   mode="?", fmt="?", flags=["cropped_or_obstructed"]))
    return out
