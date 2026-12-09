# -*- coding: utf-8 -*-
"""Heterogeneity analysis (Fig. 5): rewriting gain dRecall (R2 - R0) stratified
by turn position and consultation topic.

Usage: python heterogeneity.py
Output: outputs/tables/heterogeneity.csv + outputs/figures/heterogeneity.png
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from src import config, attributes, rewrite, retrieve, evaluate
from src.evaluate import recall_at_k

def main():
    convs = attributes.load_dataset()[:config.FULL_DIALOGS]
    laws = attributes.load_law_library()
    print(f"Dialogues: {len(convs)} | provisions: {len(laws)}")

    retriever = retrieve.load_retriever("dense", laws=laws)
    cache = rewrite.load_cache()
    relevant = evaluate.build_relevant_map(convs)

    # Per-query delta_recall together with turn and topic.
    rows = []
    for conv in convs:
        cid = conv.get("id", conv.get("conv_id", ""))
        ctype = conv.get("type", "unknown")
        for t, rnd in enumerate(conv.get("rounds", []), start=1):
            q = rnd.get("question", "").strip()
            if not q:
                continue
            r2 = cache.get((cid, t, "r2"), q)
            rel = relevant.get((cid, t), [])
            dr = recall_at_k(retriever.search(r2, k=config.TOP_K), rel) - recall_at_k(retriever.search(q, k=config.TOP_K), rel)
            rows.append({"turn": t, "type": ctype, "delta": dr})
    print(f"Queries: {len(rows)}")

    # Stratify by turn.
    print("\n=== Stratified by turn ===")
    turn_rows = []
    for t in range(1, 6):
        ds = [r["delta"] for r in rows if r["turn"] == t]
        turn_rows.append({"turn": t, "n": len(ds), "mean_delta": float(np.mean(ds)),
                          "pos_ratio": float(np.mean([1 if d > 0 else 0 for d in ds]))})
        print(turn_rows[-1])

    # Stratify by topic, keeping categories with n >= 30.
    print("\n=== Stratified by consultation topic (n>=30) ===")
    type_map = {}
    for r in rows:
        type_map.setdefault(r["type"], []).append(r["delta"])
    type_rows = []
    for ctype, ds in sorted(type_map.items(), key=lambda kv: -len(kv[1])):
        if len(ds) >= 30:
            type_rows.append({"type": ctype, "n": len(ds), "mean_delta": float(np.mean(ds)),
                              "pos_ratio": float(np.mean([1 if d > 0 else 0 for d in ds]))})
    for tr in sorted(type_rows, key=lambda x: -x["mean_delta"])[:12]:
        print(tr)

    # Save the table.
    df1 = __import__("pandas").DataFrame(turn_rows)
    df2 = __import__("pandas").DataFrame(sorted(type_rows, key=lambda x: -x["mean_delta"]))
    with open(os.path.join(config.TABLES_DIR, "heterogeneity.csv"), "w", encoding="utf-8-sig") as f:
        f.write("=== by_turn ===\n")
        f.write(df1.to_csv(index=False))
        f.write("\n=== by_topic ===\n")
        f.write(df2.to_csv(index=False))
    print("\nTable saved: outputs/tables/heterogeneity.csv")

    # Plot the two panels.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    # Left: turn position.
    ts = [r["turn"] for r in turn_rows]
    md = [r["mean_delta"] for r in turn_rows]
    pos = [r["pos_ratio"] for r in turn_rows]
    ax = axes[0]
    bars = ax.bar(ts, md, color="#8BC8EA", width=0.55)
    ax.set_xlabel("Turn position"); ax.set_ylabel("Mean delta Recall (R2 - R0)")
    ax.set_title("(a) By turn position")
    ax.axhline(0, color="#888", lw=0.8)
    for b, v, p in zip(bars, md, pos):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.001 if v >= 0 else -0.006),
                f"{v:+.4f}\n({p:.0%} pos)", ha="center", fontsize=8.5)
    # Right: top 10 topics.
    top = sorted(type_rows, key=lambda x: -x["mean_delta"])[:10]
    names = [t["type"][:12] for t in top][::-1]
    vals = [t["mean_delta"] for t in top][::-1]
    ax = axes[1]
    ax.barh(range(len(names)), vals, color="#94D8C3")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Mean delta Recall (R2 - R0)")
    ax.set_title("(b) By consultation topic (top 10)")
    ax.axvline(0, color="#888", lw=0.8)
    for i, v in enumerate(vals):
        ax.text(v + (0.001 if v >= 0 else -0.008), i, f"{v:+.4f}", va="center", fontsize=8.5)
    plt.tight_layout()
    out = os.path.join(config.FIGURES_DIR, "heterogeneity.png")
    plt.savefig(out, dpi=150)
    print(f"Figure saved: {out}")


if __name__ == "__main__":
    main()