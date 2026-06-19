"""Runtime configuration: paths, model ids, thresholds, provider selection.

All secrets come from environment variables only (never hardcoded). Paths are
resolved relative to the repo so the code runs from anywhere.
"""
from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
CACHE_DIR = CODE_DIR / ".cache"
JUDGMENTS_DIR = CACHE_DIR / "judgments"

SAMPLE_CLAIMS = DATASET_DIR / "sample_claims.csv"
TEST_CLAIMS = DATASET_DIR / "claims.csv"
USER_HISTORY = DATASET_DIR / "user_history.csv"
EVIDENCE_REQS = DATASET_DIR / "evidence_requirements.csv"

DEFAULT_OUTPUT = REPO_ROOT / "output.csv"

# --- Provider / model selection (env-driven) ---
VLM_PROVIDER = os.getenv("VLM_PROVIDER", "replay")  # anthropic | gemini | openai | replay
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
ANTHROPIC_ESCALATION_MODEL = os.getenv("ANTHROPIC_ESCALATION_MODEL", "claude-opus-4-8")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")

MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "4"))
ENABLE_PROMPT_CACHE = os.getenv("ENABLE_PROMPT_CACHE", "true").lower() == "true"
TEMPERATURE = float(os.getenv("VLM_TEMPERATURE", "0"))

# --- Image pre-screen thresholds (calibrated to the dataset in prescreen.py) ---
MAX_IMAGE_EDGE = 1568           # Sonnet 4.6 native vision cap
BLUR_VAR_THRESHOLD = 60.0       # Laplacian variance below this => blurry_image candidate
LOW_LIGHT_MEAN = 55.0           # mean luma below this => low_light candidate
GLARE_MEAN = 215.0              # mean luma above this => glare/overexposed candidate
GLARE_BRIGHT_FRACTION = 0.35    # fraction of near-white pixels above which => glare candidate
