# -*- coding: utf-8 -*-
"""获取 LexRAG 原始数据（不把第三方数据提交进本仓库）。

用法：
    python scripts/download_lexrag.py

行为：
    1) 优先 git clone --depth 1 https://github.com/CSHaitao/LexRAG.git 到
       data/raw/LexRAG/；
    2) 没有 git 时，用 urllib 下载 dataset.json 与 law_library.jsonl 到
       data/raw/LexRAG/data/；
    3) 校验对话数、查询数、法条数。

重要：LexRAG 上游仓库当前没有 LICENSE 文件。使用/再分发前必须向作者确认许可。
本脚本只做下载，不改变上游文件的版权归属。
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
    print(f"下载 {url} -> {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)


def fetch():
    if DATA.joinpath("dataset.json").exists() and DATA.joinpath("law_library.jsonl").exists():
        print(f"已存在，跳过下载: {DATA}")
        return
    if shutil.which("git"):
        if not DEST.exists():
            print(f"git clone --depth 1 {REPO} -> {DEST}")
            subprocess.check_call(["git", "clone", "--depth", "1", REPO, str(DEST)])
        else:
            print(f"目录已存在，尝试 git pull: {DEST}")
            subprocess.check_call(["git", "-C", str(DEST), "pull", "--ff-only"])
        return
    print("未找到 git，改用 urllib 直接下载两个数据文件。")
    for name in FILES:
        _download(f"{RAW}/{name}", DATA / name)


def verify():
    dataset = DATA / "dataset.json"
    laws = DATA / "law_library.jsonl"
    if not dataset.exists() or not laws.exists():
        raise SystemExit(f"数据缺失: {dataset} 或 {laws}")
    with open(dataset, "r", encoding="utf-8") as f:
        convs = json.load(f)
    if isinstance(convs, dict) and "conversations" in convs:
        convs = convs["conversations"]
    n_queries = sum(len(c.get("conversation", c.get("rounds", []))) for c in convs)
    n_laws = sum(1 for line in open(laws, "r", encoding="utf-8") if line.strip())
    print(f"对话: {len(convs)} | 查询: {n_queries} | 法条: {n_laws}")
    if len(convs) != 1013 or n_queries != 5065:
        print("警告：对话/查询数与论文口径（1,013 / 5,065）不一致。")
    if n_laws != 17229:
        print(f"警告：法条数为 {n_laws}，投稿口径为 17,229（上游 README 写 17,228）。")


if __name__ == "__main__":
    fetch()
    verify()
    print("\n完成。下一步：python scripts/verify_data.py")
