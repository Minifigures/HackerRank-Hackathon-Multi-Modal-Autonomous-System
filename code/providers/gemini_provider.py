"""Google Gemini vision provider (free-tier fallback).

Same rubric + Pydantic schema as the Anthropic path, via the google-genai SDK with
native structured output (response_schema). Used for zero-cost reproduction or on
Anthropic 429/529.
"""
from __future__ import annotations

import os
from typing import Dict, List

from config import GEMINI_MODEL, TEMPERATURE
from providers.base import VLMProvider, image_bytes
from rubric import SYSTEM_PROMPT, claim_user_text, fewshot_text
from schema import VLMJudgment


class GeminiProvider(VLMProvider):
    name = "gemini"

    def __init__(self, model: str = GEMINI_MODEL):
        from google import genai  # lazy import
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set")
        self.genai = genai
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def judge(self, claim, image_abs_paths, image_ids, *, strategy="zero_shot") -> VLMJudgment:
        from google.genai import types

        system = SYSTEM_PROMPT if strategy == "zero_shot" else SYSTEM_PROMPT + "\n\n" + fewshot_text()
        parts: List[object] = []
        for img_id, path in zip(image_ids, image_abs_paths):
            parts.append(types.Part.from_text(text=f"{img_id} ({path.split('/')[-1]}):"))
            parts.append(types.Part.from_bytes(data=image_bytes(path), mime_type="image/jpeg"))
        parts.append(types.Part.from_text(text=claim_user_text(claim["claim_object"], claim["user_claim"], image_ids)))

        resp = self.client.models.generate_content(
            model=self.model,
            contents=[types.Content(role="user", parts=parts)],
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=TEMPERATURE,
                response_mime_type="application/json",
                response_schema=VLMJudgment,
            ),
        )
        if getattr(resp, "parsed", None) is not None:
            parsed = resp.parsed
            return parsed if isinstance(parsed, VLMJudgment) else VLMJudgment.model_validate(parsed)
        return VLMJudgment.model_validate_json(resp.text)
