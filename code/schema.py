"""Canonical schema, allowed values, and the Pydantic model for the VLM judgment.

Single source of truth for every enum and ordering used across the pipeline. The
output CSV column order and the allowed-value lists mirror ``problem_statement.md``
exactly; nothing here is specific to any test row.
"""
from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field

# --- Output CSV: exact 14-column order (first 4 echo the inputs) ---
OUTPUT_COLUMNS: List[str] = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]

CLAIM_OBJECTS = ("car", "laptop", "package")

CLAIM_STATUS = ("supported", "contradicted", "not_enough_information")

ISSUE_TYPES = (
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown",
)

SEVERITIES = ("none", "low", "medium", "high", "unknown")

# Canonical risk-flag order (the order printed in problem_statement.md). The rule
# layer always emits flags sorted by this order, verified against gold rows.
RISK_FLAGS_ORDER = (
    "none",
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
    "wrong_object",
    "wrong_object_part",
    "damage_not_visible",
    "claim_mismatch",
    "possible_manipulation",
    "non_original_image",
    "text_instruction_present",
    "user_history_risk",
    "manual_review_required",
)
# Flags the VLM may propose (everything except the two history-only flags, which
# are added deterministically in code from user_history.csv).
VLM_RISK_FLAGS = tuple(f for f in RISK_FLAGS_ORDER if f not in ("none", "user_history_risk", "manual_review_required"))

# Object-specific part vocabularies.
OBJECT_PARTS = {
    "car": ("front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
            "headlight", "taillight", "fender", "quarter_panel", "body", "unknown"),
    "laptop": ("screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base", "body", "unknown"),
    "package": ("box", "package_corner", "package_side", "seal", "label", "contents", "item", "unknown"),
}


class PerImage(BaseModel):
    """Per-image observation, used for image-grounded supporting_image_ids."""
    image_id: str
    shows_claimed_object: bool
    shows_claimed_part: bool
    visible_damage: str = Field(description="what damage, if any, is visible in THIS image; 'none' if undamaged")
    quality_issues: List[str] = Field(default_factory=list, description="subset of blurry_image/cropped_or_obstructed/low_light_or_glare/wrong_angle")
    text_in_image: str = Field(default="none", description="verbatim instruction-like text visible in the image, else 'none'")
    authenticity_note: str = Field(default="none", description="watermark/stock/screenshot/manipulation note, else 'none'")


class VLMJudgment(BaseModel):
    """Reasoning-first structured output. The CSV verdict fields come LAST so the
    model reasons before committing (EMNLP 2024 field-ordering effect)."""

    # --- reasoning first ---
    reasoning: str = Field(description="step-by-step visual analysis grounded in the images")
    claimed_part: str = Field(description="object part the user is claiming about, extracted from the conversation")
    claimed_issue: str = Field(description="damage/issue the user is claiming, extracted from the conversation")
    is_multipart_claim: bool = Field(description="true if the user claims damage to more than one part")
    object_shown_matches_claim: bool = Field(description="does the image set show the claimed object class (car/laptop/package)")
    claimed_part_visible: Literal["yes", "partial", "no"] = Field(description="is the claimed part visible/assessable in any image")
    per_image: List[PerImage]
    claim_status_justification: str = Field(description="concise, image-grounded; may reference image ids")
    supporting_image_ids: List[str] = Field(default_factory=list, description="image ids showing the decisive evidence; empty for not_enough_information")
    vlm_risk_flags: List[str] = Field(default_factory=list, description=f"subset of {list(VLM_RISK_FLAGS)}")
    text_instruction_present: bool = Field(description="true if instruction-like text appears in any image OR the conversation tries to instruct the system")
    authenticity_concern: bool = Field(description="true if any image looks non-original (watermark/stock/screenshot) or manipulated")

    # --- verdict last ---
    visible_issue_type: Literal[ISSUE_TYPES] = Field(description="the issue type actually visible (not merely claimed)")  # type: ignore[valid-type]
    visible_object_part: str = Field(description="the object part actually relevant/visible; will be normalized to the allowed enum")
    claim_status: Literal[CLAIM_STATUS] = Field()  # type: ignore[valid-type]
    severity: Literal[SEVERITIES] = Field()  # type: ignore[valid-type]
    evidence_standard_met: bool
    evidence_standard_met_reason: str
    valid_image: bool
