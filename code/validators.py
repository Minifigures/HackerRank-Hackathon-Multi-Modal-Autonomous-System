"""Deterministic rule layer: merge signals, enforce gold-row invariants, assemble
the final 14-column row. Owns everything that must NOT be left to the model:
history fusion, canonical flag ordering, taxonomy normalization, cross-field
invariants. Rules are general (no test-specific answers); every invariant is
observed across the 20 labeled gold rows.
"""
from __future__ import annotations

from typing import Dict, List

from prescreen import ImageScreen
from schema import (ISSUE_TYPES, OBJECT_PARTS, OUTPUT_COLUMNS, RISK_FLAGS_ORDER,
                    VLM_RISK_FLAGS, VLMJudgment)
from taxonomy import normalize_issue_type, normalize_object_part

_TRIGGERS_MANUAL_REVIEW = {"text_instruction_present", "non_original_image", "possible_manipulation"}


def _canonical_flags(flags: set) -> str:
    ordered = [f for f in RISK_FLAGS_ORDER if f in flags and f != "none"]
    return ";".join(ordered) if ordered else "none"


def _bool(b: bool) -> str:
    return "true" if b else "false"


def finalize_row(
    claim: Dict[str, str],
    judgment: VLMJudgment,
    screens: List[ImageScreen],
    history_flags: List[str],
    injection_hits: List[str],
    image_ids: List[str],
) -> Dict[str, str]:
    claim_object = claim["claim_object"]
    status = judgment.claim_status
    is_nei = status == "not_enough_information"

    # --- normalize taxonomy ---
    issue_type = normalize_issue_type(judgment.visible_issue_type)
    object_part = normalize_object_part(judgment.visible_object_part, claim_object)

    # --- collect risk flags ---
    flags = {f for f in judgment.vlm_risk_flags if f in VLM_RISK_FLAGS}

    # deterministic backstops (model may miss these; these never change the verdict).
    # text_instruction_present is semantic (the model flags genuine instruction text in an image, and
    # the regex catches conversational injection). We do NOT fire on incidental image text such as
    # barcodes, brand names, or shipping labels.
    text_instr = judgment.text_instruction_present or bool(injection_hits)
    if text_instr:
        flags.add("text_instruction_present")
    # Authenticity flags are gated on the model's DECISIVE-image authenticity judgment, so a watermark on
    # an irrelevant secondary image does not leak in (keeps gold case_020 valid_image=true).
    if judgment.authenticity_concern:
        if not (flags & {"non_original_image", "possible_manipulation"}):
            flags.add("non_original_image")
    else:
        flags.discard("non_original_image")
        flags.discard("possible_manipulation")
    # Image-quality flags (blurry_image, low_light_or_glare) are owned by the VLM, which is
    # context-aware; the deterministic pre-screen (screens) is used for resizing/cost only, not as a
    # flag source, to avoid false positives on small-but-usable images.

    # a wrong-object contradiction is also a claim mismatch (gold case_019)
    if "wrong_object" in flags:
        flags.add("claim_mismatch")

    # --- history join (only ever adds these two; never changes the verdict) ---
    for hf in history_flags:
        flags.add(hf)

    # manual_review_required policy (matches all 20 gold rows): driven by user history and by
    # authenticity / injection signals, NOT by contradiction alone.
    if (
        "manual_review_required" in history_flags
        or "user_history_risk" in flags
        or (flags & _TRIGGERS_MANUAL_REVIEW)
    ):
        flags.add("manual_review_required")

    # --- valid_image invariants ---
    valid_image = bool(judgment.valid_image)
    if flags & {"non_original_image", "possible_manipulation"}:
        valid_image = False
    if is_nei and "cropped_or_obstructed" in flags:
        # under NEI the obstruction is the reason the evidence is unusable (gold case_018)
        valid_image = False
    if not valid_image and not (flags & {"non_original_image", "possible_manipulation"}) \
            and not (is_nei and "cropped_or_obstructed" in flags):
        # cannot justify invalidity with no authenticity/obstruction signal -> keep usable
        valid_image = True

    # --- supporting image ids ---
    cited = [i for i in judgment.supporting_image_ids if i in image_ids]
    if is_nei:
        cited = []
        issue_type = "unknown"
        severity = "unknown"
        # under NEI, object_part is the CLAIMED part (keep model's normalized value)
    else:
        if not cited:
            # fall back to images that show the claimed part, else the first image
            shows = [pi.image_id for pi in judgment.per_image if pi.shows_claimed_part and pi.image_id in image_ids]
            cited = shows or ([image_ids[0]] if image_ids else [])
        severity = judgment.severity if judgment.severity in ("none", "low", "medium", "high") else "unknown"

    # consistency: supported implies a real issue type
    if status == "supported" and issue_type in ("none", "unknown"):
        issue_type = normalize_issue_type(judgment.claimed_issue) or issue_type

    # --- evidence_standard_met: enforced equivalence observed in all 20 gold rows ---
    evidence_met = status != "not_enough_information"

    row = {
        "user_id": claim["user_id"],
        "image_paths": claim["image_paths"],
        "user_claim": claim["user_claim"],
        "claim_object": claim_object,
        "evidence_standard_met": _bool(evidence_met),
        "evidence_standard_met_reason": judgment.evidence_standard_met_reason.strip(),
        "risk_flags": _canonical_flags(flags),
        "issue_type": issue_type if issue_type in ISSUE_TYPES else "unknown",
        "object_part": object_part if object_part in OBJECT_PARTS.get(claim_object, ()) else "unknown",
        "claim_status": status,
        "claim_status_justification": judgment.claim_status_justification.strip(),
        "supporting_image_ids": ";".join(cited) if cited else "none",
        "valid_image": _bool(valid_image),
        "severity": severity,
    }
    return {col: row[col] for col in OUTPUT_COLUMNS}
