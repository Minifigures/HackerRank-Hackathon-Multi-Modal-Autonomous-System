"""Per-field metric registry for structured predictions vs gold.

Field types demand different metrics (PLAN.md sec.7): macro-F1 for categoricals,
quadratic-weighted kappa for ordinal severity, Jaccard for set-valued fields,
token-overlap F1 for free text, and a 10k-resample bootstrap 95% CI for the
composite (n=20 -> never CLT/t-intervals).
"""
from __future__ import annotations

import random
from typing import Dict, List, Sequence, Set, Tuple

_SEV_ORD = {"none": 0, "low": 1, "medium": 2, "high": 3}


def accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    if not gold:
        return 0.0
    return sum(g == p for g, p in zip(gold, pred)) / len(gold)


def multiclass_metrics(gold: Sequence[str], pred: Sequence[str]) -> Dict:
    labels = sorted(set(gold) | set(pred))
    per: Dict[str, Dict[str, float]] = {}
    f1s = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        support = sum(g == lab for g in gold)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per[lab] = {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3), "support": support}
        if support > 0:  # macro over classes present in gold
            f1s.append(f1)
    return {
        "accuracy": round(accuracy(gold, pred), 3),
        "macro_f1": round(sum(f1s) / len(f1s), 3) if f1s else 0.0,
        "per_class": per,
        "confusion": _confusion(gold, pred, labels),
    }


def _confusion(gold, pred, labels) -> Dict[str, Dict[str, int]]:
    m = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(gold, pred):
        m[g][p] += 1
    return m


def quadratic_weighted_kappa(gold: Sequence[str], pred: Sequence[str]) -> Tuple[float, int]:
    """QWK over the ordinal severities; pairs with 'unknown' are excluded."""
    pairs = [(g, p) for g, p in zip(gold, pred) if g in _SEV_ORD and p in _SEV_ORD]
    if not pairs:
        return 0.0, 0
    n = len(pairs)
    K = 4
    O = [[0] * K for _ in range(K)]
    for g, p in pairs:
        O[_SEV_ORD[g]][_SEV_ORD[p]] += 1
    gold_hist = [sum(O[i]) for i in range(K)]
    pred_hist = [sum(O[i][j] for i in range(K)) for j in range(K)]
    num = den = 0.0
    for i in range(K):
        for j in range(K):
            w = ((i - j) ** 2) / ((K - 1) ** 2)
            e = gold_hist[i] * pred_hist[j] / n
            num += w * O[i][j]
            den += w * e
    return (round(1 - num / den, 3) if den else 1.0), n


def set_field_metrics(gold_sets: List[Set[str]], pred_sets: List[Set[str]]) -> Dict:
    jacc = []
    exact = 0
    tp = fp = fn = 0
    for g, p in zip(gold_sets, pred_sets):
        inter = len(g & p)
        union = len(g | p)
        jacc.append(1.0 if union == 0 else inter / union)
        exact += int(g == p)
        tp += inter
        fp += len(p - g)
        fn += len(g - p)
    micro_p = tp / (tp + fp) if (tp + fp) else 0.0
    micro_r = tp / (tp + fn) if (tp + fn) else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
    n = len(gold_sets) or 1
    return {
        "jaccard_mean": round(sum(jacc) / n, 3),
        "exact_match": round(exact / n, 3),
        "micro_precision": round(micro_p, 3),
        "micro_recall": round(micro_r, 3),
        "micro_f1": round(micro_f1, 3),
    }


def per_label_pr(gold_sets: List[Set[str]], pred_sets: List[Set[str]], labels: Sequence[str]) -> Dict[str, Dict]:
    out = {}
    for lab in labels:
        tp = sum(lab in g and lab in p for g, p in zip(gold_sets, pred_sets))
        fp = sum(lab not in g and lab in p for g, p in zip(gold_sets, pred_sets))
        fn = sum(lab in g and lab not in p for g, p in zip(gold_sets, pred_sets))
        support = sum(lab in g for g in gold_sets)
        if support == 0 and (tp + fp) == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        out[lab] = {"precision": round(prec, 3), "recall": round(rec, 3), "support": support}
    return out


def token_f1(a: str, b: str) -> float:
    ta, tb = set(a.lower().split()), set(b.lower().split())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    p = inter / len(tb)
    r = inter / len(ta)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def bootstrap_ci(per_item: Sequence[float], n_resamples: int = 10000, seed: int = 0) -> Dict[str, float]:
    items = list(per_item)
    if not items:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0}
    rng = random.Random(seed)
    k = len(items)
    means = []
    for _ in range(n_resamples):
        s = sum(items[rng.randrange(k)] for _ in range(k))
        means.append(s / k)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples)]
    return {"mean": round(sum(items) / k, 3), "lo": round(lo, 3), "hi": round(hi, 3)}
