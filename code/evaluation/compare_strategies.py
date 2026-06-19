"""Compare >=2 configurations on the labeled sample set with a paired bootstrap
permutation test (n=20 -> no parametric assumptions).

Primary comparison (zero extra model calls): the FULL pipeline (VLM + deterministic
rule layer) vs RAW VLM output (verdict fields mapped straight to the schema, no
history fusion / invariants / canonical ordering). This quantifies what the
engineered rule layer adds. If few-shot judgments exist, a prompt-strategy
comparison (zero-shot vs few-shot) is added too.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CACHE_DIR, JUDGMENTS_DIR, SAMPLE_CLAIMS  # noqa: E402
from dataio import image_ids as ids_of  # noqa: E402
from dataio import load_claims, parse_image_paths, resolve_image  # noqa: E402
from evaluation.evaluate import per_row_score  # noqa: E402
from history import history_risk_flags  # noqa: E402
from injection import scan_conversation  # noqa: E402
from prescreen import screen_images  # noqa: E402
from providers.replay_provider import ReplayProvider  # noqa: E402
from schema import ISSUE_TYPES, OBJECT_PARTS, OUTPUT_COLUMNS  # noqa: E402
from taxonomy import normalize_issue_type, normalize_object_part  # noqa: E402
from validators import finalize_row  # noqa: E402


def _raw_row(claim: Dict[str, str], j) -> Dict[str, str]:
    """Map the VLM verdict straight to the output schema, with NO rule layer."""
    co = claim["claim_object"]
    is_nei = j.claim_status == "not_enough_information"
    issue = "unknown" if is_nei else normalize_issue_type(j.visible_issue_type)
    part = normalize_object_part(j.visible_object_part, co)
    sev = "unknown" if is_nei else j.severity
    flags = [f for f in j.vlm_risk_flags] or ["none"]
    row = {
        "user_id": claim["user_id"], "image_paths": claim["image_paths"],
        "user_claim": claim["user_claim"], "claim_object": co,
        "evidence_standard_met": "true" if j.evidence_standard_met else "false",
        "evidence_standard_met_reason": j.evidence_standard_met_reason,
        "risk_flags": ";".join(flags),
        "issue_type": issue if issue in ISSUE_TYPES else "unknown",
        "object_part": part if part in OBJECT_PARTS.get(co, ()) else "unknown",
        "claim_status": j.claim_status, "claim_status_justification": j.claim_status_justification,
        "supporting_image_ids": ";".join(j.supporting_image_ids) if j.supporting_image_ids else "none",
        "valid_image": "true" if j.valid_image else "false", "severity": sev,
    }
    return {c: row[c] for c in OUTPUT_COLUMNS}


def _rows_for(claims, judgments_dir: Path, full: bool) -> List[Dict[str, str]]:
    provider = ReplayProvider(judgments_dir=judgments_dir)
    out = []
    for c in claims:
        rel = parse_image_paths(c["image_paths"])
        abs_paths = [resolve_image(r) for r in rel]
        ids = ids_of(c["image_paths"])
        try:
            j = provider.judge(c, abs_paths, ids)
        except FileNotFoundError:
            return []
        if full:
            out.append(finalize_row(c, j, screen_images(abs_paths), history_risk_flags(c["user_id"]),
                                    scan_conversation(c["user_claim"]), ids))
        else:
            out.append(_raw_row(c, j))
    return out


def _per_row(gold, pred):
    by = {(r["user_id"], r["image_paths"]): r for r in pred}
    return [per_row_score(g, by[(g["user_id"], g["image_paths"])]) for g in gold if (g["user_id"], g["image_paths"]) in by]


def paired_permutation(a: List[float], b: List[float], n: int = 10000, seed: int = 0) -> float:
    """Two-sided p-value for mean(a)-mean(b) via sign-flip permutation."""
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    obs = abs(sum(diffs) / len(diffs))
    count = 0
    for _ in range(n):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(s / len(diffs)) >= obs - 1e-12:
            count += 1
    return round(count / n, 4)


def main() -> None:
    gold = load_claims(SAMPLE_CLAIMS)
    configs = []
    full = _rows_for(gold, JUDGMENTS_DIR, full=True)
    raw = _rows_for(gold, JUDGMENTS_DIR, full=False)
    configs.append(("full_pipeline (VLM+rules)", _per_row(gold, full)))
    configs.append(("raw_vlm (no rule layer)", _per_row(gold, raw)))

    fewshot_dir = CACHE_DIR / "judgments_fewshot"
    if (fewshot_dir / "sample").exists():
        fs = _rows_for(gold, fewshot_dir, full=True)
        if fs:
            configs.append(("full_pipeline (few-shot prompt)", _per_row(gold, fs)))

    print("# Strategy / configuration comparison (n=20)\n")
    for name, scores in configs:
        mean = sum(scores) / len(scores)
        print(f"- {name}: composite={mean:.3f}")
    base = configs[0][1]
    print("\n## paired permutation test vs full_pipeline")
    for name, scores in configs[1:]:
        p = paired_permutation(base, scores)
        d = sum(base) / len(base) - sum(scores) / len(scores)
        print(f"- full_pipeline vs {name}: delta={d:+.3f}  p={p}")


if __name__ == "__main__":
    main()
