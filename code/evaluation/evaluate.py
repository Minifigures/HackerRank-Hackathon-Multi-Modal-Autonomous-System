"""Score predictions against gold and render a readable report.

Composite weighted score with per-field metrics and a bootstrap 95% CI.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation import metrics as M  # noqa: E402
from schema import RISK_FLAGS_ORDER  # noqa: E402

# Composite weights (decision-weighted).
WEIGHTS = {
    "claim_status": 0.30,
    "issue_type": 0.12,
    "object_part": 0.12,
    "severity": 0.10,
    "risk_flags": 0.12,
    "supporting_image_ids": 0.08,
    "evidence_standard_met": 0.06,
    "valid_image": 0.06,
    "justification": 0.04,
}
_SEV_ORD = {"none": 0, "low": 1, "medium": 2, "high": 3}


def _to_set(value: str) -> Set[str]:
    parts = {p.strip() for p in (value or "").split(";") if p.strip()}
    parts.discard("none")
    return parts


def _sev_score(g: str, p: str) -> float:
    if g == p:
        return 1.0
    if g in _SEV_ORD and p in _SEV_ORD:
        return max(0.0, 1.0 - abs(_SEV_ORD[g] - _SEV_ORD[p]) / 3.0) * 0.5  # partial credit for ordinal closeness
    return 0.0


def per_row_score(g: Dict[str, str], p: Dict[str, str]) -> float:
    s = 0.0
    s += WEIGHTS["claim_status"] * (g["claim_status"] == p["claim_status"])
    s += WEIGHTS["issue_type"] * (g["issue_type"] == p["issue_type"])
    s += WEIGHTS["object_part"] * (g["object_part"] == p["object_part"])
    s += WEIGHTS["severity"] * _sev_score(g["severity"], p["severity"])
    gr, pr = _to_set(g["risk_flags"]), _to_set(p["risk_flags"])
    s += WEIGHTS["risk_flags"] * (1.0 if not (gr | pr) else len(gr & pr) / len(gr | pr))
    gi, pi = _to_set(g["supporting_image_ids"]), _to_set(p["supporting_image_ids"])
    s += WEIGHTS["supporting_image_ids"] * (1.0 if not (gi | pi) else len(gi & pi) / len(gi | pi))
    s += WEIGHTS["evidence_standard_met"] * (str(g["evidence_standard_met"]).lower() == str(p["evidence_standard_met"]).lower())
    s += WEIGHTS["valid_image"] * (str(g["valid_image"]).lower() == str(p["valid_image"]).lower())
    s += WEIGHTS["justification"] * M.token_f1(g["claim_status_justification"], p["claim_status_justification"])
    return s


def evaluate(gold: List[Dict[str, str]], pred: List[Dict[str, str]]) -> Dict:
    by_pred = {(r["user_id"], r["image_paths"]): r for r in pred}
    g_rows, p_rows = [], []
    for g in gold:
        key = (g["user_id"], g["image_paths"])
        if key in by_pred:
            g_rows.append(g)
            p_rows.append(by_pred[key])
    n = len(g_rows)

    def col(rows, c):
        return [r[c] for r in rows]

    report: Dict[str, object] = {"n": n}
    report["claim_status"] = M.multiclass_metrics(col(g_rows, "claim_status"), col(p_rows, "claim_status"))
    report["issue_type"] = M.multiclass_metrics(col(g_rows, "issue_type"), col(p_rows, "issue_type"))
    report["object_part"] = M.multiclass_metrics(col(g_rows, "object_part"), col(p_rows, "object_part"))
    sev_acc = M.accuracy(col(g_rows, "severity"), col(p_rows, "severity"))
    qwk, qn = M.quadratic_weighted_kappa(col(g_rows, "severity"), col(p_rows, "severity"))
    report["severity"] = {"accuracy": round(sev_acc, 3), "qwk": qwk, "qwk_n": qn}
    report["evidence_standard_met"] = {"accuracy": round(M.accuracy(
        [str(r["evidence_standard_met"]).lower() for r in g_rows],
        [str(r["evidence_standard_met"]).lower() for r in p_rows]), 3)}
    report["valid_image"] = {"accuracy": round(M.accuracy(
        [str(r["valid_image"]).lower() for r in g_rows],
        [str(r["valid_image"]).lower() for r in p_rows]), 3)}
    gr = [_to_set(r["risk_flags"]) for r in g_rows]
    pr = [_to_set(r["risk_flags"]) for r in p_rows]
    report["risk_flags"] = M.set_field_metrics(gr, pr)
    report["risk_flags_per_label"] = M.per_label_pr(gr, pr, RISK_FLAGS_ORDER)
    gi = [_to_set(r["supporting_image_ids"]) for r in g_rows]
    pi = [_to_set(r["supporting_image_ids"]) for r in p_rows]
    report["supporting_image_ids"] = M.set_field_metrics(gi, pi)

    per_row = [per_row_score(g, p) for g, p in zip(g_rows, p_rows)]
    report["composite"] = M.bootstrap_ci(per_row)
    report["rows"] = [
        {"user_id": g["user_id"], "case": g["image_paths"].split("/")[-2] if "/" in g["image_paths"] else "",
         "score": round(s, 3),
         "gold_status": g["claim_status"], "pred_status": p["claim_status"]}
        for g, p, s in zip(g_rows, p_rows, per_row)
    ]
    return report


def format_report(rep: Dict) -> str:
    L = [f"# Sample evaluation (n={rep['n']})", ""]
    c = rep["composite"]
    L.append(f"**Composite weighted score: {c['mean']}**  (95% bootstrap CI [{c['lo']}, {c['hi']}])")
    L.append("")
    cs = rep["claim_status"]
    L.append(f"- claim_status: acc={cs['accuracy']} macro-F1={cs['macro_f1']}")
    for lab, m in cs["per_class"].items():
        L.append(f"    - {lab}: P={m['precision']} R={m['recall']} F1={m['f1']} (n={m['support']})")
    it = rep["issue_type"]; op = rep["object_part"]
    L.append(f"- issue_type: acc={it['accuracy']} macro-F1={it['macro_f1']}")
    L.append(f"- object_part: acc={op['accuracy']} macro-F1={op['macro_f1']}")
    sv = rep["severity"]
    L.append(f"- severity: acc={sv['accuracy']} QWK={sv['qwk']} (n={sv['qwk_n']})")
    L.append(f"- evidence_standard_met: acc={rep['evidence_standard_met']['accuracy']}")
    L.append(f"- valid_image: acc={rep['valid_image']['accuracy']}")
    rf = rep["risk_flags"]
    L.append(f"- risk_flags: jaccard={rf['jaccard_mean']} exact={rf['exact_match']} microF1={rf['micro_f1']}")
    for lab, m in rep["risk_flags_per_label"].items():
        L.append(f"    - {lab}: P={m['precision']} R={m['recall']} (n={m['support']})")
    si = rep["supporting_image_ids"]
    L.append(f"- supporting_image_ids: jaccard={si['jaccard_mean']} exact={si['exact_match']}")
    L.append("")
    L.append("## claim_status confusion (gold rows x predicted cols)")
    labels = sorted(cs["confusion"].keys())
    L.append("| gold\\pred | " + " | ".join(labels) + " |")
    L.append("|" + "---|" * (len(labels) + 1))
    for g in labels:
        L.append(f"| {g} | " + " | ".join(str(cs['confusion'][g][p]) for p in labels) + " |")
    L.append("")
    L.append("## worst rows")
    for r in sorted(rep["rows"], key=lambda x: x["score"])[:8]:
        L.append(f"- {r['case']} ({r['user_id']}): score={r['score']} gold={r['gold_status']} pred={r['pred_status']}")
    return "\n".join(L)
