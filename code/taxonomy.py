"""Closest-match normalization of free VLM labels onto the fixed enums.

General mapping rules only (documented in PLAN.md sec.3). No test-specific answers.
"""
from __future__ import annotations

from schema import ISSUE_TYPES, OBJECT_PARTS

# Synonyms / near-misses -> allowed issue_type.
_ISSUE_ALIASES = {
    "shatter": "glass_shatter", "shattered": "glass_shatter", "glass_shattered": "glass_shatter",
    "cracked": "crack", "cracks": "crack", "fracture": "crack", "hairline_crack": "crack",
    "dented": "dent", "dents": "dent", "deformation": "dent", "deformed": "dent",
    "scratched": "scratch", "scratches": "scratch", "scuff": "scratch", "scrape": "scratch", "paint_scratch": "scratch", "mark": "scratch",
    "broken": "broken_part", "break": "broken_part", "broken_component": "broken_part", "tire_flat": "broken_part", "flat_tire": "broken_part", "lamp_broken": "broken_part",
    "missing": "missing_part", "missing_component": "missing_part", "missing_key": "missing_part", "keys_missing": "missing_part", "keycap_missing": "missing_part", "missing_contents": "missing_part", "contents_missing": "missing_part",
    "torn": "torn_packaging", "tear": "torn_packaging", "torn_seal": "torn_packaging", "open_box": "torn_packaging", "opened": "torn_packaging",
    "crushed": "crushed_packaging", "crush": "crushed_packaging", "crushed_box": "crushed_packaging", "dented_box": "crushed_packaging",
    "water": "water_damage", "wet": "water_damage", "liquid_damage": "water_damage", "moisture": "water_damage",
    "stained": "stain", "oil_stain": "stain", "oily_mark": "stain", "discoloration": "stain",
    "no_damage": "none", "undamaged": "none", "intact": "none", "clean": "none",
}

# Synonyms / near-misses -> allowed object_part (object-aware where needed).
_PART_ALIASES = {
    "grille": "front_bumper", "grill": "front_bumper", "front_grille": "front_bumper", "bumper": "front_bumper",
    "front": "front_bumper", "rear": "rear_bumper", "back_bumper": "rear_bumper", "rear_bumper_area": "rear_bumper",
    "mirror": "side_mirror", "wing_mirror": "side_mirror", "side_view_mirror": "side_mirror",
    "head_light": "headlight", "head_lamp": "headlight", "front_light": "headlight",
    "tail_light": "taillight", "tail_lamp": "taillight", "back_light": "taillight", "rear_light": "taillight",
    "front_glass": "windshield", "windscreen": "windshield", "front_windshield": "windshield",
    "panel": "body", "body_panel": "body", "side_panel": "quarter_panel", "wheel": "body", "tire": "body", "tyre": "body",
    "display": "screen", "monitor": "screen", "lcd": "screen",
    "keys": "keyboard", "keypad": "keyboard", "keycap": "keyboard",
    "touchpad": "trackpad", "palm_rest": "trackpad", "palmrest": "base",
    "hinge_area": "hinge", "outer_lid": "lid", "cover": "lid",
    "edge": "corner", "outer_corner": "corner",
    "carton": "box", "cardboard_box": "box", "parcel": "box", "mailer": "box", "shipping_box": "box",
    "corner_of_box": "package_corner", "box_corner": "package_corner",
    "side": "package_side", "box_side": "package_side", "surface": "package_side",
    "tape": "seal", "flap": "seal", "seal_area": "seal",
    "shipping_label": "label", "address_label": "label",
    "inside": "contents", "inner_item": "contents", "product": "item", "inner_product": "item",
}


def _norm(s: str) -> str:
    return (s or "").strip().lower().replace(" ", "_").replace("-", "_")


def normalize_issue_type(value: str) -> str:
    v = _norm(value)
    if v in ISSUE_TYPES:
        return v
    if v in _ISSUE_ALIASES:
        return _ISSUE_ALIASES[v]
    # substring fallback
    for key, mapped in _ISSUE_ALIASES.items():
        if key in v:
            return mapped
    for canon in ISSUE_TYPES:
        if canon in v:
            return canon
    return "unknown"


def normalize_object_part(value: str, claim_object: str) -> str:
    allowed = OBJECT_PARTS.get(claim_object, ("unknown",))
    v = _norm(value)
    if v in allowed:
        return v
    if v in _PART_ALIASES and _PART_ALIASES[v] in allowed:
        return _PART_ALIASES[v]
    for key, mapped in _PART_ALIASES.items():
        if key in v and mapped in allowed:
            return mapped
    for canon in allowed:
        if canon != "unknown" and canon in v:
            return canon
    return "unknown"
