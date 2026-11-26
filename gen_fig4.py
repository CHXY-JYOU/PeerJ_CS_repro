# -*- coding: utf-8 -*-
"""生成端指标对比图（Fig. 2/4）：读取 outputs/tables/gen_summary.csv，避免硬编码数字。

用法：
    python gen_fig4.py
输出：
    outputs/figures/generation_metrics.png
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SUMMARY = os.path.join(PROJECT_ROOT, "outputs", "tables", "gen_summary.csv")
OUT = os.path.join(PROJECT_ROOT, "outputs", "figures", "generation_metrics.png")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

metrics = ["rouge_l", "bleu", "bertscore", "kw_acc"]
labels = ["ROUGE-L", "BLEU", "BERTScore", "Keyword Acc."]
strategies = ["r0", "r1", "r2", "router"]
display = {"r0": "R0", "r1": "R1", "r2": "R2", "router": "Router"}
colors = {"r0": "#9EACEA", "r1": "#8BC8EA", "r2": "#94D8C3", "router": "#E4D48F"}

with open(SUMMARY, "r", encoding="utf-8-sig", newline="") as f:
    rows = {r["strategy"].lower(): r for r in csv.DictReader(f)}


def value(strategy, metric):
    return float(rows[strategy][metric])


fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6))
for ax, metric, label in zip(axes, metrics, labels):
    vals = [value(s, metric) for s in strategies]
    bars = ax.bar([display[s] for s in strategies], vals,
                  color=[colors[s] for s in strategies], width=0.58)
    ax.set_title(label, fontsize=11)
    ax.set_ylim(0, max(vals) * 1.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02,
                f"{v:.4f}", ha="center", fontsize=8)
    ax.tick_params(labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.suptitle("Generation quality by rewriting strategy (qwen-plus, test set N = 1,010)",
             fontsize=12, y=1.04)
plt.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"图已保存: {OUT}")
