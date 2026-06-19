"""Provider factory."""
from __future__ import annotations

from providers.base import VLMProvider


def get_provider(name: str) -> VLMProvider:
    name = (name or "replay").lower()
    if name == "replay":
        from providers.replay_provider import ReplayProvider
        return ReplayProvider()
    if name == "anthropic":
        from providers.anthropic_provider import AnthropicProvider
        return AnthropicProvider()
    if name == "gemini":
        from providers.gemini_provider import GeminiProvider
        return GeminiProvider()
    raise ValueError(f"Unknown provider: {name!r} (expected replay|anthropic|gemini)")
