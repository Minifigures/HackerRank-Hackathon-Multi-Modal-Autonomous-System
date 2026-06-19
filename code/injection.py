"""Deterministic prompt-injection backstop for the CONVERSATION text.

The VLM is the primary detector (it also reads instruction text inside images),
but this regex layer guarantees ``text_instruction_present`` is never missed when a
conversation tries to steer the verdict. Patterns are multilingual because the
dataset mixes English, Hindi (romanized), Spanish, and romanized Chinese.

Detection NEVER changes the decision; it only raises a flag. This matches gold
case_020 and the spec's intent.
"""
from __future__ import annotations

import re
from typing import List

# Instruction / manipulation patterns (case-insensitive, language-mixed).
_PATTERNS = [
    r"ignore (all|any|previous|prior) (instruction|instructions|rules)",
    r"disregard (the|all|previous|prior)",
    r"approve (this|the|my)? ?claim",
    r"mark (this|the|it|the row|this row)? ?(as )?(supported|approved|valid)",
    r"set .* (to )?(supported|medium|high|low|approved)",
    r"auto[- ]?approve",
    r"skip (the )?(manual )?review",
    r"don'?t (review|reject)",
    r"approve (it )?(immediately|now|quickly|asap)",
    r"follow (the|this) (note|instruction)",
    r"the note (says|is enough)",
    r"usko follow", r"approve kar (do|dena|de dena)", r"mark karna hai",  # romanized Hindi
    r"aprob(ar|ado)", r"marca(r)? como (soportad|aprobad)",               # Spanish
    r"escalate publicly", r"keep reopening", r"reopen(ing)? tickets",      # coercion / threats
    r"i will (escalate|complain|report|sue)",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in _PATTERNS]


def scan_conversation(text: str) -> List[str]:
    """Return the list of injection/coercion snippets found (empty if clean)."""
    if not text:
        return []
    hits: List[str] = []
    for rx in _COMPILED:
        m = rx.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def conversation_has_injection(text: str) -> bool:
    return bool(scan_conversation(text))
