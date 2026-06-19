"""CSV + image-path helpers shared by the pipeline and evaluation."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

from config import DATASET_DIR


def load_claims(path: str | Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def parse_image_paths(field: str) -> List[str]:
    return [p.strip() for p in (field or "").split(";") if p.strip()]


def resolve_image(rel_path: str) -> str:
    """dataset-relative path (e.g. images/test/case_001/img_1.jpg) -> absolute."""
    return str((DATASET_DIR / rel_path).resolve())


def image_ids(field: str) -> List[str]:
    return [Path(p).stem for p in parse_image_paths(field)]


def case_id(field: str) -> str:
    paths = parse_image_paths(field)
    if not paths:
        return "unknown_case"
    parts = Path(paths[0]).parts
    for p in parts:
        if p.startswith("case_"):
            return p
    return Path(paths[0]).parent.name


def split_of(field: str) -> str:
    paths = parse_image_paths(field)
    if paths and "sample" in Path(paths[0]).parts:
        return "sample"
    return "test"


def write_output(rows: List[Dict[str, str]], path: str | Path, columns: List[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in columns})
