# -*- coding: utf-8 -*-
"""Precompute provision embeddings (standalone process, resumable).

Usage:
    python precompute_vectors.py

Features:
- Encoded in chunks (500 provisions per chunk by default), so an interrupted
  run resumes where it stopped
- Chunks are merged into cache/law_vectors_dense.npy on completion, which
  retrieve.py picks up automatically
- Progress is written to cache/precompute.log
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Fill all CPU inference threads explicitly.
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count()))
os.environ.setdefault("MKL_NUM_THREADS", str(os.cpu_count()))
import torch
torch.set_num_threads(os.cpu_count())

from src import config
from src.retrieve import DenseRetriever

CHUNK = 500
ENCODE_BATCH = 16  # On a 12 GB RTX 3060 a batch of 64 exhausts memory and throughput collapses; 16 is the most stable setting.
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
    # Load the provision library.
    with open(config.LAW_LIBRARY_PATH, "r", encoding="utf-8") as f:
        laws = [json.loads(l) for l in f if l.strip()]
    texts = [law.get("name", law.get("title", "")) + config.LAW_SEPARATOR + law.get("content", "") for law in laws]
    n = len(texts)
    log(f"Provisions: {n}")

    # Chunks already on disk.
    done_parts = {}
    for fn in os.listdir(PART_DIR):
        if fn.startswith("part_") and fn.endswith(".npy"):
            start = int(fn.split("_")[1].replace(".npy", ""))
            done_parts[start] = os.path.join(PART_DIR, fn)
    log(f"Existing progress: {len(done_parts)} chunks / {n // CHUNK + (1 if n % CHUNK else 0)} total")

    # Load the model once.
    r = DenseRetriever(laws=[])
    embedder = r.embedder
    log(f"Model loaded, device: {embedder.device}")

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
        log(f"Chunk {start//CHUNK + 1}: {len(chunk)} provisions in {el:.0f}s "
            f"({rate:.1f}/s), {min(done_count, n)}/{n} done, about {eta:.0f} min remaining")

    # Merge the chunks.
    log("Merging chunks ...")
    starts = sorted(done_parts.keys())
    vecs = np.concatenate([np.load(done_parts[s]) for s in starts], axis=0)
    np.save(FINAL, vecs)
    log(f"Done: {FINAL} ({vecs.shape[0]} x {vecs.shape[1]})")
    # Remove the temporary chunks.
    for s in starts:
        os.remove(done_parts[s])
    log("Chunks cleaned up")


if __name__ == "__main__":
    main()