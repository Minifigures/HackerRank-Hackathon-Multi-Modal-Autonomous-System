"""Replay provider: read precomputed VLM judgments from disk.

This is how the submitted predictions are produced without a live API key: Claude
vision (via the agent-harness generation step) writes one judgment JSON per claim
to code/.cache/judgments/<split>/<case_id>.json using the SAME rubric and schema as
the API providers. The deterministic rule layer then runs over these. With an
ANTHROPIC_API_KEY or GEMINI_API_KEY the corresponding live provider reproduces them.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from config import JUDGMENTS_DIR
from dataio import case_id, split_of
from providers.base import VLMProvider
from schema import VLMJudgment


class ReplayProvider(VLMProvider):
    name = "replay"

    def __init__(self, judgments_dir: Path = JUDGMENTS_DIR):
        self.judgments_dir = Path(judgments_dir)

    def _path(self, claim: Dict[str, str]) -> Path:
        return self.judgments_dir / split_of(claim["image_paths"]) / f"{case_id(claim['image_paths'])}.json"

    def judge(self, claim, image_abs_paths, image_ids, *, strategy="zero_shot") -> VLMJudgment:
        p = self._path(claim)
        if not p.exists():
            raise FileNotFoundError(
                f"No replay judgment for {case_id(claim['image_paths'])} at {p}. "
                "Run the generation step first, or set VLM_PROVIDER=anthropic|gemini with a key."
            )
        data = json.loads(p.read_text(encoding="utf-8"))
        return VLMJudgment.model_validate(data)
