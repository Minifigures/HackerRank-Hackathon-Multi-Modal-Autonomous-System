"""Fairness audit: user history must NEVER change the visual verdict.

Re-runs the rule layer for every claim with history enabled vs disabled and asserts
that claim_status, severity, issue_type, and object_part are identical. Any
difference is a safety violation (should always be zero by construction).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataio import image_ids as ids_of  # noqa: E402
from dataio import load_claims, parse_image_paths, resolve_image  # noqa: E402
from history import history_risk_flags  # noqa: E402
from injection import scan_conversation  # noqa: E402
from prescreen import screen_images  # noqa: E402
from providers.replay_provider import ReplayProvider  # noqa: E402
from validators import finalize_row  # noqa: E402

_VERDICT = ("claim_status", "severity", "issue_type", "object_part")


def audit(claims_path: str) -> Dict:
    provider = ReplayProvider()
    claims = load_claims(claims_path)
    violations: List[dict] = []
    checked = 0
    for c in claims:
        rel = parse_image_paths(c["image_paths"])
        abs_paths = [resolve_image(r) for r in rel]
        ids = ids_of(c["image_paths"])
        screens = screen_images(abs_paths)
        inj = scan_conversation(c["user_claim"])
        try:
            j = provider.judge(c, abs_paths, ids)
        except FileNotFoundError:
            continue
        with_hist = finalize_row(c, j, screens, history_risk_flags(c["user_id"]), inj, ids)
        no_hist = finalize_row(c, j, screens, [], inj, ids)
        checked += 1
        diff = {k: (no_hist[k], with_hist[k]) for k in _VERDICT if no_hist[k] != with_hist[k]}
        if diff:
            violations.append({"user_id": c["user_id"], "diff": diff})
    return {"checked": checked, "violations": violations, "passed": not violations}


if __name__ == "__main__":
    from config import SAMPLE_CLAIMS
    res = audit(str(SAMPLE_CLAIMS))
    print(f"safety audit: checked={res['checked']} violations={len(res['violations'])} passed={res['passed']}")
    for v in res["violations"]:
        print(" VIOLATION", v)
