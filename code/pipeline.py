"""Per-claim orchestration: pre-screen -> conversation scan -> history join ->
VLM judgment -> rule layer -> final row. Parallelized for live providers.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

from config import MAX_CONCURRENCY
from dataio import image_ids as ids_of
from dataio import parse_image_paths, resolve_image
from history import history_risk_flags
from injection import scan_conversation
from prescreen import screen_images
from providers.base import VLMProvider
from validators import finalize_row


def process_claim(claim: Dict[str, str], provider: VLMProvider, strategy: str = "zero_shot") -> Dict[str, str]:
    rel_paths = parse_image_paths(claim["image_paths"])
    abs_paths = [resolve_image(r) for r in rel_paths]
    image_ids = ids_of(claim["image_paths"])

    screens = screen_images(abs_paths)
    injection_hits = scan_conversation(claim["user_claim"])
    hist_flags = history_risk_flags(claim["user_id"])

    judgment = provider.judge(claim, abs_paths, image_ids, strategy=strategy)
    return finalize_row(claim, judgment, screens, hist_flags, injection_hits, image_ids)


def run(claims: List[Dict[str, str]], provider: VLMProvider, strategy: str = "zero_shot",
        concurrency: int = MAX_CONCURRENCY) -> List[Dict[str, str]]:
    if provider.name == "replay" or concurrency <= 1:
        return [process_claim(c, provider, strategy) for c in claims]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(lambda c: process_claim(c, provider, strategy), claims))
