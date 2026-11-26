# -*- coding: utf-8 -*-
"""下载本文使用的嵌入模型 BAAI/bge-large-zh-v1.5 到 models/。

用法（推荐 ModelScope，国内直连）：
    python scripts/download_models.py --source modelscope
备选（HuggingFace 镜像）：
    set HF_ENDPOINT=https://hf-mirror.com
    python scripts/download_models.py --source hf

模型约 1.3 GB；下载后 src/retrieve.py 会自动优先加载本地目录。
不要把这个目录提交到 GitHub。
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
        print("未安装 modelscope，请先执行: python -m pip install modelscope")
        sys.exit(1)
    print(f"[ModelScope] 下载 {MS_ID} -> {LOCAL_DIR}（约 1.3 GB）")
    os.makedirs(os.path.dirname(LOCAL_DIR), exist_ok=True)
    path = snapshot_download(MS_ID, local_dir=LOCAL_DIR)
    print(f"完成。模型位于: {path}")
    return path


def via_hf():
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("未安装 huggingface_hub，请先执行: python -m pip install huggingface_hub")
        sys.exit(1)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    print(f"[HF] 端点: {endpoint} | 下载 {HF_ID} -> {LOCAL_DIR}")
    os.makedirs(os.path.dirname(LOCAL_DIR), exist_ok=True)
    path = snapshot_download(HF_ID, local_dir=LOCAL_DIR)
    print(f"完成。模型位于: {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["modelscope", "hf"], default="modelscope")
    args = parser.parse_args()
    if args.source == "modelscope":
        via_modelscope()
    else:
        via_hf()
