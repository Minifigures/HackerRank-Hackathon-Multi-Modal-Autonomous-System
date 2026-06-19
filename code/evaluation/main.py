"""Evaluation entry point.

Runs the pipeline on the labeled sample set, scores predictions vs gold, runs the
safety audit, and writes a report. Default provider is replay (precomputed
Claude-vision judgments); pass --provider anthropic|gemini with a key for live runs.

Usage: python code/evaluation/main.py [--provider replay] [--strategy zero_shot]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CODE_DIR, SAMPLE_CLAIMS, VLM_PROVIDER  # noqa: E402
from dataio import load_claims, write_output  # noqa: E402
from evaluation import safety_audit  # noqa: E402
from evaluation.evaluate import evaluate, format_report  # noqa: E402
from pipeline import run  # noqa: E402
from providers import get_provider  # noqa: E402
from schema import OUTPUT_COLUMNS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=VLM_PROVIDER)
    ap.add_argument("--strategy", default="zero_shot", choices=["zero_shot", "few_shot"])
    ap.add_argument("--out", default=str(CODE_DIR / "evaluation" / "sample_predictions.csv"))
    args = ap.parse_args()

    gold = load_claims(SAMPLE_CLAIMS)
    provider = get_provider(args.provider)
    preds = run(gold, provider, strategy=args.strategy, concurrency=1)
    write_output(preds, args.out, OUTPUT_COLUMNS)

    rep = evaluate(gold, preds)
    text = format_report(rep)
    print(text)

    audit = safety_audit.audit(str(SAMPLE_CLAIMS))
    print(f"\nsafety audit: checked={audit['checked']} violations={len(audit['violations'])} passed={audit['passed']}")

    report_path = CODE_DIR / "evaluation" / "_last_report.md"
    report_path.write_text(text + f"\n\nsafety_audit: passed={audit['passed']} (checked {audit['checked']})\n", encoding="utf-8")


if __name__ == "__main__":
    main()
