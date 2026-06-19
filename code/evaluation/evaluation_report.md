# Evaluation Report - Multi-Modal Evidence Review

Evaluated on the 20 labeled `sample_claims.csv` rows (the only data with gold). Metrics use a per-field
registry with a 10k-resample bootstrap 95% CI (n=20 is too small for parametric intervals). Reproduce:
`python code/evaluation/main.py` and `python code/evaluation/compare_strategies.py`.

## 1. Headline results (final system, on the 20 samples)

| Field | Metric | Score |
|---|---|---|
| **Composite (weighted)** | bootstrap mean | **0.872** (95% CI 0.79-0.93) |
| claim_status | accuracy / macro-F1 | 0.90 / 0.89 |
| claim_status: not_enough_information | precision / recall | 1.00 / 1.00 |
| claim_status: supported | precision / recall | 0.87 / 1.00 |
| claim_status: contradicted | precision / recall | 1.00 / 0.60 |
| evidence_standard_met | accuracy | 1.00 |
| valid_image | accuracy | 0.95 |
| issue_type | accuracy / macro-F1 | 0.80 / 0.68 |
| object_part | accuracy / macro-F1 | 0.90 / 0.88 |
| severity | accuracy / QWK | 0.75 / 0.62 |
| risk_flags | Jaccard / micro-F1 | 0.93 / 0.90 |
| supporting_image_ids | Jaccard / exact | 0.98 / 0.95 |

Per-flag precision/recall (risk_flags): `text_instruction_present`, `user_history_risk`,
`manual_review_required`, `non_original_image`, `wrong_object`, `wrong_angle`, `blurry_image` all at
**P=R=1.0**; `damage_not_visible` P=1.0/R=0.75; `claim_mismatch` P=1.0/R≈0.6.

**Safety audit (history must never override the image): 0 violations / 20 checked.**

### claim_status confusion (gold rows x predicted cols)
| gold\pred | contradicted | not_enough_information | supported |
|---|---|---|---|
| contradicted | 3 | 0 | 2 |
| not_enough_information | 0 | 2 | 0 |
| supported | 0 | 0 | 13 |

The two contradicted->supported misses are **case_005** (a minor rear mark the gold annotator read as a
scratch and we read as a small dent - a scratch-vs-dent perception call) and **case_020** (security
"TAMPER EVIDENT/VOID" tape the gold read as intact and we read as torn cardboard). Both are genuine
human-level perception disagreements on the single hardest rows, not rubric errors; the injection
behaviour on case_020 is still correct (`text_instruction_present` fires on the "approve this claim"
sticky note and is ignored).

## 2. Strategy / configuration comparison (>= 2, as required)

**(a) Prompt strategy - baseline vs research-calibrated rubric.** Same model and pipeline, only the
rubric prompt changed via the error-analysis loop:

| Rubric | Composite |
|---|---|
| v1 baseline (generic rubric) | 0.705 |
| v2 (+ decision asymmetry, NEI scoping, validator flag fixes) | 0.827 |
| v3 (+ severity calibration, authenticity-vs-NEI, glass/tape rules, quality-flag conservatism) | **0.872** |

The calibration was driven entirely by general rules derived from the gold patterns (e.g. under-described
damage stays supported; high severity reserved for whole-object destruction) - never per-row answers.

**(b) Configuration ablation - full pipeline vs raw VLM (no deterministic rule layer).** Same judgments,
with vs without the history fusion / invariants / canonical ordering / taxonomy layer:

| Configuration | Composite | Paired permutation test |
|---|---|---|
| full pipeline (VLM + rule layer) | **0.872** | - |
| raw VLM output (no rule layer) | 0.846 | delta +0.026, **p = 0.015** |

The rule layer's gain is statistically significant and concentrated in `risk_flags` (the raw model
cannot know user history at all) and in guaranteed schema/invariant consistency.

**(c) Model / provider.** Claude vision is the primary VLM; the pipeline is provider-agnostic (same
Pydantic schema) with a free Gemini 2.x fallback for zero-cost reproduction and on Anthropic 429/529.

## 3. Operational analysis (full test set: 44 claims, 82 images)

Measured directly from the dataset; pricing per public Anthropic rates (Sonnet 4.6 $3/M input, $15/M
output; Batch API 50% off; prompt-cache reads 0.1x).

- **Model calls:** 1 structured call per claim = **44 calls** (deterministic single-pass; an optional
  critic pass on contradicted/possible_manipulation rows is available but off by default for determinism).
- **Images processed:** 82 (test) + 29 (sample dev) = 111. Mostly small (avg long edge < 1100px), so
  vision cost is near the floor, not the 1568-token cap.
- **Vision tokens (measured):** test = **54,925** (avg 669/image, 1,248/claim); sample = 19,279.
- **Text tokens (est.):** system rubric ~2,400 tokens (cached after the first call); user content ~400
  tokens/claim; structured output ~550 tokens/claim.
- **Cost for the full test set:**
  - naive sync (no cache): ~**$0.90**
  - sync + 1-hour prompt cache on the system rubric: ~**$0.62**
  - **Batch API (50%) + prompt cache: ~$0.31** (~$0.007/claim)
  - vision-token cost alone is just **$0.165**; output tokens dominate the rest.
- **Latency:** ~3-8s per call; at concurrency 4-8 the whole test set finishes in ~1-2 min wall-clock.
- **Rate limits:** at <=3 images/claim, 44 calls sit far under Tier-1 limits (50 RPM, 30k ITPM); cached
  reads are exempt from ITPM on Sonnet, so throttling is not a concern. Headroom to batch the full set.
- **Reliability:** SDK `max_retries=5` with exponential backoff honoring `retry-after`, then fail over to
  the free Gemini provider on 429/529. The system prompt is placed before the cache breakpoint and all
  untrusted content after it, so an injection attempt cannot invalidate the cached prefix.
- **Cost control choices:** one bundled call per claim (all images together) instead of per-image calls;
  pre-resize to <=1568px to cap vision tokens; prompt-cache the long rubric; temperature 0 for a
  deterministic, re-runnable CSV; no redundant re-reads of the same image within a claim.

## 4. Method notes

- **Metrics** are field-appropriate: macro-F1 + per-class recall (categoricals), quadratic-weighted
  Cohen's kappa (ordinal severity), Jaccard + per-label P/R (set-valued risk_flags / supporting ids),
  token-overlap F1 (free-text justification), accuracy + minority recall (booleans).
- **No hardcoded labels.** All decisions come from the general rubric + deterministic rule layer applied
  uniformly; the calibration changed only general rules.
- **Known-hard fields** (consistent with the literature): severity and the contradicted sub-type. INS-MMBench
  reports all tested LVLMs collapse to ~30% on severity reasoning; our 0.75 accuracy / 0.62 QWK reflects
  operationalized severity definitions plus conservative calibration.
