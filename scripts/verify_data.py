# -*- coding: utf-8 -*-
"""Validate LexRAG data integrity: dialogue count, query count, required
fields, provision count and duplicate identifiers.

Usage:
    python scripts/verify_data.py

Exit codes: 0 = passed; 1 = data missing or required fields absent;
2 = counts differ from the manuscript (warning only).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("LEXRAG_ROOT", ROOT / "data" / "raw" / "LexRAG"))
DATA = BASE / "data"
DATASET = DATA / "dataset.json"
LAWS = DATA / "law_library.jsonl"
EXPECTED_DIALOGUES = 1013
EXPECTED_QUERIES = 5065
EXPECTED_LAWS = {17229}


def main():
    if not DATASET.exists() or not LAWS.exists():
        print(f"Missing data files: {DATASET} or {LAWS}")
        print("Run first: python scripts/download_lexrag.py")
        return 1

    with open(DATASET, "r", encoding="utf-8") as f:
        raw = json.load(f)
    convs = raw.get("conversations", raw) if isinstance(raw, dict) else raw

    n_queries = 0
    bad_rounds = 0
    for conv in convs:
        rounds = conv.get("conversation", conv.get("rounds", []))
        n_queries += len(rounds)
        for rnd in rounds:
            if not rnd.get("user") and not rnd.get("question"):
                bad_rounds += 1

    laws = []
    bad_laws = 0
    with open(LAWS, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                laws.append(json.loads(line))
            except json.JSONDecodeError:
                bad_laws += 1
                print(f"Line {i} is not valid JSON")

    law_ids = {law.get("id") for law in laws}
    print(f"Dialogues: {len(convs)} (expected {EXPECTED_DIALOGUES})")
    print(f"Queries: {n_queries} (expected {EXPECTED_QUERIES})")
    print(f"Provisions: {len(laws)} (manuscript: 17,229; upstream README: 17,228)")
    print(f"Unique provision ids: {len(law_ids)}")
    print(f"Turns without user/question: {bad_rounds}")
    print(f"Invalid JSON provision lines: {bad_laws}")

    ok = True
    if len(convs) != EXPECTED_DIALOGUES or n_queries != EXPECTED_QUERIES:
        print("Counts differ from the manuscript; check the data version.")
        ok = False
    if bad_rounds or bad_laws:
        print("Missing fields or invalid lines found; data are not reproducible as-is.")
        ok = False
    if len(laws) not in EXPECTED_LAWS:
        print("Provision count differs from the manuscript; reconcile before submitting.")
        ok = False
    if len(law_ids) != len(laws):
        print("Duplicate provision ids; retrieval results may not be reproducible.")
        ok = False

    print("\nResult:", "PASSED" if ok else "FAILED")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())