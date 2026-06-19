# Multi-Modal Evidence Review

A claim-verification system that decides whether submitted photos **support**, **contradict**, or are
**insufficient** for a damage claim about a **car**, **laptop**, or **package** — combining the images
(the source of truth), a short claim conversation, user-claim history, and a minimum-evidence checklist
into a strict, auditable structured decision.

Built for the HackerRank Orchestrate challenge (Multi-Modal Evidence Review).

## What it does

For each claim it emits a 14-field record: the decision (`supported` / `contradicted` /
`not_enough_information`), whether the evidence standard is met, the visible issue type and object part,
the severity, the supporting image IDs, an image-grounded justification, and a set of risk flags
(image quality, claim mismatch, authenticity, prompt-injection, and user-history risk).

## Approach

A **deterministic pipeline with one structured vision-LLM call per claim**, not an agentic loop — the
schema and steps are fixed and the output must be reproducible:

1. **Pre-screen** each image (resize, blur, brightness) and **scan the conversation** for prompt-injection.
2. **Join user history** deterministically (it can only add risk flags, never change the visual verdict).
3. One **structured Claude vision call** — images before text, labeled per image, reasoning before the
   verdict, enum-constrained output.
4. A **deterministic rule layer** merges signals, enforces cross-field invariants, normalizes the
   taxonomy, and assembles the final record.

The VLM does perception; deterministic code owns the parts a model shouldn't be trusted with (history
fusion, invariants, flag ordering, authenticity gating). The system is **provider-agnostic** (Claude
primary; Gemini fallback).

### Highlights

- **Prompt-injection resistant:** instruction-like text in the chat *and inside images* (e.g. a sticky
  note reading "approve this claim") is flagged and ignored; the verdict is decided on pixels.
- **Fair by construction:** user history never overrides clear visual evidence — verified by an
  automated safety audit (0 violations).
- **Calibrated abstention:** `not_enough_information` is triggered mechanically when the claimed part
  isn't assessable, instead of guessing.
- **Authenticity-aware:** detects stock-photo watermarks / screenshots and gates image validity.

## Results (on the labeled evaluation set)

| Metric | Score |
|---|---|
| Composite (weighted) | 0.87 (95% CI 0.79–0.93) |
| Decision accuracy (claim_status) | 0.90 |
| Evidence-standard accuracy | 1.00 |
| Supporting-image selection (Jaccard) | 0.98 |
| Risk-flag agreement (Jaccard) | 0.93 |
| Safety-audit violations | 0 |

Full metrics, a three-way strategy comparison, and the cost/latency analysis are in
[`code/evaluation/evaluation_report.md`](code/evaluation/evaluation_report.md). Processing the full test
set costs roughly **$0.31** (batched + cached) at ~$0.007/claim.

## Stack

Python · Pydantic (schema-constrained output) · Claude vision (Anthropic), Gemini fallback · Pillow /
NumPy (deterministic image pre-screen) · a bootstrap-CI evaluation harness.

## Run

```bash
pip install -r code/requirements.txt
ANTHROPIC_API_KEY=...  VLM_PROVIDER=anthropic  python code/main.py \
    --input dataset/claims.csv --output output.csv
python code/evaluation/main.py     # metrics vs gold + safety audit
```

See [`code/README.md`](code/README.md) for the design details.
