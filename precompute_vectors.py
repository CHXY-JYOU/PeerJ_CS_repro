# -*- coding: utf-8 -*-
"""法条向量预计算脚本（独立进程，断点续传）。

用法:
    D:\\anaconda202608\\python.exe precompute_vectors.py

特性:
- 分块编码（默认每 500 条一存），中途崩溃可续跑
- 完成后合并为 cache/law_vectors_dense.npy（retrieve.py 自动命中）
- 进度写入 cache/precompute.log
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# CPU 推理线程显式拉满
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count()))
os.environ.setdefault("MKL_NUM_THREADS", str(os.cpu_count()))
import torch
torch.set_num_threads(os.cpu_count())

from src import config
from src.retrieve import DenseRetriever

CHUNK = 500
ENCODE_BATCH = 16  # RTX 3060 12GB 上 batch 64 显存爆满导致速度雪崩，16 最稳
LOG = os.path.join(config.PROJECT_ROOT, "cache", "precompute.log")
PART_DIR = os.path.join(config.PROJECT_ROOT, "cache", "parts")
FINAL = os.path.join(config.PROJECT_ROOT, "cache", "law_vectors_dense.npy")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    os.makedirs(PART_DIR, exist_ok=True)
    # 加载法条
    with open(config.LAW_LIBRARY_PATH, "r", encoding="utf-8") as f:
        laws = [json.loads(l) for l in f if l.strip()]
    texts = [law.get("name", law.get("title", "")) + "。" + law.get("content", "") for law in laws]
    n = len(texts)
    log(f"法条总数: {n}")

    # 已完成的块
    done_parts = {}
    for fn in os.listdir(PART_DIR):
        if fn.startswith("part_") and fn.endswith(".npy"):
            start = int(fn.split("_")[1].replace(".npy", ""))
            done_parts[start] = os.path.join(PART_DIR, fn)
    log(f"已有进度: {len(done_parts)} 块 / 共 {n // CHUNK + (1 if n % CHUNK else 0)} 块")

    # 加载模型（只加载一次）
    r = DenseRetriever(laws=[])
    embedder = r.embedder
    log(f"模型加载完成，device: {embedder.device}")

    t0 = time.time()
    for start in range(0, n, CHUNK):
        if start in done_parts:
            continue
        chunk = texts[start:start + CHUNK]
        t1 = time.time()
        vecs = embedder.encode(chunk, normalize_embeddings=True,
                               batch_size=ENCODE_BATCH, show_progress_bar=False)
        vecs = np.asarray(vecs, dtype="float32")
        np.save(os.path.join(PART_DIR, f"part_{start}.npy"), vecs)
        done_parts[start] = os.path.join(PART_DIR, f"part_{start}.npy")
        el = time.time() - t1
        rate = len(chunk) / el
        done_count = len(done_parts) * CHUNK
        eta = (n - done_count) / rate / 60
        log(f"块 {start//CHUNK + 1}: {len(chunk)} 条用时 {el:.0f}s "
            f"({rate:.1f} 条/s)，累计 {min(done_count, n)}/{n}，预计剩余 {eta:.0f} 分钟")

    # 合并
    log("合并分块...")
    starts = sorted(done_parts.keys())
    vecs = np.concatenate([np.load(done_parts[s]) for s in starts], axis=0)
    np.save(FINAL, vecs)
    log(f"完成: {FINAL} ({vecs.shape[0]} x {vecs.shape[1]})")
    # 清理分块
    for s in starts:
        os.remove(done_parts[s])
    log("分块已清理")


if __name__ == "__main__":
    main()
