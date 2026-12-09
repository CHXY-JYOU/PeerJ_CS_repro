# -*- coding: utf-8 -*-
"""Fetch the LexRAG source data (third-party data is not redistributed here).

Usage:
    python scripts/download_lexrag.py

Behaviour:
    1) Preferred: git clone --depth 1 https://github.com/CSHaitao/LexRAG.git
       into data/raw/LexRAG/;
    2) If git is unavailable, download dataset.json and law_library.jsonl with
       urllib into data/raw/LexRAG/data/;
    3) Verify the number of dialogues, queries and legal provisions.

Important: the upstream LexRAG repository currently ships no LICENSE file.
Permission must be obtained from the authors before use or redistribution.
This script only downloads files and does not alter upstream copyright.
"""
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = Path(os.environ.get("LEXRAG_ROOT", ROOT / "data" / "raw" / "LexRAG"))
DATA = DEST / "data"
REPO = "https://github.com/CSHaitao/LexRAG.git"
RAW = "https://raw.githubusercontent.com/CSHaitao/LexRAG/main/data"
FILES = ("dataset.json", "law_library.jsonl")


def _download(url, path):
    print(f"Downloading {url} -> {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)


def fetch():
    if DATA.joinpath("dataset.json").exists() and DATA.joinpath("law_library.jsonl").exists():
        print(f"Already present, skipping download: {DATA}")
        return
    if shutil.which("git"):
        if not DEST.exists():
            print(f"git clone --depth 1 {REPO} -> {DEST}")
            subprocess.check_call(["git", "clone", "--depth", "1", REPO, str(DEST)])
        else:
            print(f"Directory exists, trying git pull: {DEST}")
            subprocess.check_call(["git", "-C", str(DEST), "pull", "--ff-only"])
        return
    print("git not found; downloading the two data files with urllib instead.")
    for name in FILES:
        _download(f"{RAW}/{name}", DATA / name)


def verify():
    dataset = DATA / "dataset.json"
    laws = DATA / "law_library.jsonl"
    if not dataset.exists() or not laws.exists():
        raise SystemExit(f"Missing data: {dataset} or {laws}")
    with open(dataset, "r", encoding="utf-8") as f:
        convs = json.load(f)
    if isinstance(convs, dict) and "conversations" in convs:
        convs = convs["conversations"]
    n_queries = sum(len(c.get("conversation", c.get("rounds", []))) for c in convs)
    n_laws = sum(1 for line in open(laws, "r", encoding="utf-8") if line.strip())
    print(f"Dialogues: {len(convs)} | queries: {n_queries} | provisions: {n_laws}")
    if len(convs) != 1013 or n_queries != 5065:
        print("Warning: dialogue/query counts differ from the paper (1,013 / 5,065).")
    if n_laws != 17229:
        print(f"Warning: {n_laws} provisions found; the manuscript reports 17,229 "
              f"(the upstream README states 17,228).")


if __name__ == "__main__":
    fetch()
    verify()
    print("\nDone. Next step: python scripts/verify_data.py")