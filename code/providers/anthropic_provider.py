"""Anthropic Claude vision provider (primary).

Single structured call per claim: images-before-text, labeled img_N, forced tool
call returning the VLMJudgment schema (grammar-constrained), system prompt cached.
Sonnet 4.6 primary; callers may escalate hard rows to Opus 4.8. Honors retries.
"""
from __future__ import annotations

import os
from typing import Dict, List

from config import (ANTHROPIC_MODEL, ENABLE_PROMPT_CACHE, TEMPERATURE)
from providers.base import VLMProvider, encode_image
from rubric import SYSTEM_PROMPT, claim_user_text, fewshot_text
from schema import VLMJudgment

_TOOL_NAME = "submit_judgment"


class AnthropicProvider(VLMProvider):
    name = "anthropic"

    def __init__(self, model: str = ANTHROPIC_MODEL, max_retries: int = 5):
        import anthropic  # imported lazily so the package isn't required for replay
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        self.client = anthropic.Anthropic(api_key=api_key, max_retries=max_retries)
        self.model = model
        self.tool = {
            "name": _TOOL_NAME,
            "description": "Return the structured damage-claim judgment.",
            "input_schema": VLMJudgment.model_json_schema(),
        }

    def _system(self, strategy: str):
        text = SYSTEM_PROMPT if strategy == "zero_shot" else SYSTEM_PROMPT + "\n\n" + fewshot_text()
        block = {"type": "text", "text": text}
        if ENABLE_PROMPT_CACHE:
            block["cache_control"] = {"type": "ephemeral"}
        return [block]

    def judge(self, claim, image_abs_paths, image_ids, *, strategy="zero_shot") -> VLMJudgment:
        content: List[dict] = []
        for img_id, path in zip(image_ids, image_abs_paths):
            b64, media = encode_image(path)
            content.append({"type": "text", "text": f"{img_id} ({path.split('/')[-1]}):"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": b64}})
        content.append({"type": "text", "text": claim_user_text(claim["claim_object"], claim["user_claim"], image_ids)})

        resp = self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            temperature=TEMPERATURE,
            system=self._system(strategy),
            tools=[self.tool],
            tool_choice={"type": "tool", "name": _TOOL_NAME},
            messages=[{"role": "user", "content": content}],
        )
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use" and block.name == _TOOL_NAME:
                return VLMJudgment.model_validate(block.input)
        raise RuntimeError(f"No tool_use returned (stop_reason={resp.stop_reason})")
