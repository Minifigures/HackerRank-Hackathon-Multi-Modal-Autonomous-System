# Multi-Modal Evidence Review

A claim-verification system that decides whether submitted images **support**, **contradict**, or give
**not enough information** for a damage claim about a **car**, **laptop**, or **package**. It reads the
images (the primary source of truth), a short multi-turn claim conversation, user history, and a
minimum-evidence checklist, and emits a strict 14-column record.

## Design in one diagram

```
claim row ─► pre-screen images (resize, blur, brightness)         deterministic
          ─► scan conversation for injection (multilingual regex)  signals
          ─► join user history (user_id -> history_flags)
                       │
                       ▼
          one structured Claude-vision call  (images-before-text, labeled img_N,
          reasoning BEFORE verdict, enum-constrained schema)
                       │
                       ▼
          rule layer (validators.py): merge VLM + pre-screen + injection + history
            flags, enforce 7 cross-field invariants, canonical flag order,
            closest-match taxonomy, assemble the exact 14-column record
                       │
                       ▼
                  output.csv
```

The VLM does perception + classification. **Deterministic code owns the parts a model should not be
trusted with**: the history join, flag ordering, cross-field invariants, and authenticity gating. This
makes the system reproducible and auditable.

## Why these choices

- **Deterministic pipeline, not an agent loop** — the schema and steps are fixed and the output must be
  reproducible.
- **Reasoning before the verdict** — the schema emits justification/observations first and the verdict
  last (committing to a verdict before reasoning degrades the contradicted-vs-insufficient distinction).
- **History never overrides the image** — the `user_id -> history_flags` join only adds
  `user_history_risk` / `manual_review_required`; `evaluation/safety_audit.py` proves it never changes
  the visual verdict (0 violations).
- **Injection is data, never instructions** — untrusted text (conversation + any text inside images) is
  datamarked; the system flags instruction-like text and ignores it, with a multilingual regex backstop.
- **Mechanical abstention** — `not_enough_information` is triggered by an explicit part-visibility check.
- **Calibrated decision asymmetry** — under-describing damage is still `supported` (images are the
  source of truth); only over-claiming, a wrong/undamaged part, a wrong object, or a wrong type is
  `contradicted`.

## Run

```bash
pip install -r code/requirements.txt

# Claude (primary) — Sonnet 4.6, Opus 4.8 escalation
ANTHROPIC_API_KEY=...  VLM_PROVIDER=anthropic  python code/main.py \
    --input dataset/claims.csv --output output.csv

# Free Gemini fallback
GEMINI_API_KEY=...  VLM_PROVIDER=gemini  python code/main.py \
    --input dataset/claims.csv --output output.csv

# Evaluate against the labeled sample set
python code/evaluation/main.py                 # per-field metrics + safety audit
python code/evaluation/compare_strategies.py   # configuration comparison, paired bootstrap
```

(The dataset is the challenge corpus and is not redistributed here; point `--input` at your own copy.
`output.csv` in this repo is the system's output on the challenge test set.)

## Providers & reproducibility

The pipeline is provider-agnostic (`code/providers/`). Set `VLM_PROVIDER` and the matching key to run it
against Claude (Sonnet 4.6 primary, Opus 4.8 escalation) or a free Gemini model — the same Pydantic
schema is enforced across providers. Secrets are read only from environment variables.

## Layout

| Path | Role |
|---|---|
| `schema.py` | allowed values, canonical orderings, Pydantic judgment model |
| `rubric.py` | the single-source rubric / system prompt + few-shot exemplars |
| `prescreen.py` `injection.py` `history.py` `taxonomy.py` | deterministic signal layers |
| `validators.py` | cross-field invariants + final 14-column record assembly |
| `providers/` | `anthropic`, `gemini` behind one interface |
| `pipeline.py` `main.py` | orchestration + entry point |
| `evaluation/` | metrics, scorer, strategy comparison, safety audit, report |

See `code/evaluation/evaluation_report.md` for metrics, the strategy comparison, and the cost/latency
analysis.
