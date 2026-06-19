"""Entry point: produce output.csv for a claims CSV.

Examples
--------
    # default: replay precomputed Claude-vision judgments -> output.csv
    python code/main.py --input dataset/claims.csv --output output.csv

    # live Anthropic API (needs ANTHROPIC_API_KEY)
    VLM_PROVIDER=anthropic python code/main.py --input dataset/claims.csv --output output.csv

    # free Gemini fallback (needs GEMINI_API_KEY)
    VLM_PROVIDER=gemini python code/main.py --input dataset/claims.csv --output output.csv
"""
from __future__ import annotations

import argparse

from config import DEFAULT_OUTPUT, MAX_CONCURRENCY, TEST_CLAIMS, VLM_PROVIDER
from dataio import load_claims, write_output
from pipeline import run
from providers import get_provider
from schema import OUTPUT_COLUMNS


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-Modal Evidence Review -> output.csv")
    ap.add_argument("--input", default=str(TEST_CLAIMS), help="claims CSV (input only)")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT), help="output CSV path")
    ap.add_argument("--provider", default=VLM_PROVIDER, help="replay | anthropic | gemini")
    ap.add_argument("--strategy", default="zero_shot", choices=["zero_shot", "few_shot"])
    ap.add_argument("--concurrency", type=int, default=MAX_CONCURRENCY)
    args = ap.parse_args()

    claims = load_claims(args.input)
    provider = get_provider(args.provider)
    print(f"[run] {len(claims)} claims | provider={provider.name} | strategy={args.strategy}")
    rows = run(claims, provider, strategy=args.strategy, concurrency=args.concurrency)
    write_output(rows, args.output, OUTPUT_COLUMNS)
    print(f"[done] wrote {len(rows)} rows -> {args.output}")


if __name__ == "__main__":
    main()
