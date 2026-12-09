# -*- coding: utf-8 -*-
"""Download the embedding model used in this study, BAAI/bge-large-zh-v1.5,
into models/.

Usage (ModelScope recommended; direct access from mainland China):
    python scripts/download_models.py --source modelscope
Alternative (HuggingFace mirror):
    set HF_ENDPOINT=https://hf-mirror.com
    python scripts/download_models.py --source hf

The model is about 1.3 GB; once downloaded, src/retrieve.py loads the local
directory automatically in preference to the online hub.
Do not commit this directory to GitHub.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config

HF_ID = "BAAI/bge-large-zh-v1.5"
MS_ID = "BAAI/bge-large-zh-v1.5"
LOCAL_DIR = config.EMBED_MODEL_LOCAL_DIR


def via_modelscope():
    try:
        from modelscope import snapshot_download
    except ImportError:
        print("modelscope is not installed; run: python -m pip install modelscope")
        sys.exit(1)
    print(f"[ModelScope] Downloading {MS_ID} -> {LOCAL_DIR} (about 1.3 GB)")
    os.makedirs(os.path.dirname(LOCAL_DIR), exist_ok=True)
    path = snapshot_download(MS_ID, local_dir=LOCAL_DIR)
    print(f"Done. Model stored at: {path}")
    return path


def via_hf():
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub is not installed; run: python -m pip install huggingface_hub")
        sys.exit(1)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    print(f"[HF] Endpoint: {endpoint} | downloading {HF_ID} -> {LOCAL_DIR}")
    os.makedirs(os.path.dirname(LOCAL_DIR), exist_ok=True)
    path = snapshot_download(HF_ID, local_dir=LOCAL_DIR)
    print(f"Done. Model stored at: {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["modelscope", "hf"], default="modelscope")
    args = parser.parse_args()
    if args.source == "modelscope":
        via_modelscope()
    else:
        via_hf()