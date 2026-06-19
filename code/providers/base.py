"""VLM provider interface + shared image encoding."""
from __future__ import annotations

import base64
import io
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

from PIL import Image

from config import MAX_IMAGE_EDGE
from schema import VLMJudgment


def encode_image(path: str, max_edge: int = MAX_IMAGE_EDGE) -> Tuple[str, str]:
    """Return (base64_jpeg, media_type) for an image, pre-resized to the vision cap."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, max_edge / max(w, h))
        if scale < 1.0:
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def image_bytes(path: str, max_edge: int = MAX_IMAGE_EDGE) -> bytes:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, max_edge / max(w, h))
        if scale < 1.0:
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class VLMProvider(ABC):
    """Given a claim + its images, return a structured VLMJudgment."""

    name = "base"

    @abstractmethod
    def judge(
        self,
        claim: Dict[str, str],
        image_abs_paths: List[str],
        image_ids: List[str],
        *,
        strategy: str = "zero_shot",
    ) -> VLMJudgment:
        ...
