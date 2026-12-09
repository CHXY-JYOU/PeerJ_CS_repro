# -*- coding: utf-8 -*-
"""Plotting helpers (matplotlib, saved under outputs/figures/).

Figure 1: gain of routed rewriting versus always-on rewriting, by feature bin.
Figure 2: performance-cost Pareto front.
Figure 3: feature-importance bar chart.

All figure labels are in English so that the generated files can be used
directly in an English manuscript. A CJK font is only needed if you add
Chinese labels of your own.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config

# Fallback fonts, including CJK families, in case Chinese labels are added.
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def fig_router_gain(rows, save=True):
    """rows: list of dicts {attr_bin, sys, delta}.

    Line plot of routed versus always-on rewriting across feature bins.
    """
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, sys_name in enumerate(df["sys"].unique()):
        sub = df[df["sys"] == sys_name]
        bins = sorted(sub["attr_bin"].unique())
        means = [sub[sub["attr_bin"] == b]["delta"].mean() for b in bins]
        ax.plot(range(len(bins)), means, marker="o", label=sys_name)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"Q{int(b)}" for b in bins])
    ax.set_xlabel("Feature bin (low to high)")
    ax.set_ylabel("Mean delta (Recall@10)")
    ax.set_title("Routed versus always-on rewriting: gain by feature bin")
    ax.legend()
    ax.grid(alpha=0.3)
    if save:
        path = os.path.join(config.FIGURES_DIR, "router_gain_scatter.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path
    return fig


def fig_cost_performance(systems, save=True):
    """systems: list of dicts {name, cost_ratio, recall}. Pareto plot."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for s in systems:
        ax.scatter(s["cost_ratio"], s["recall"], s=90, label=s["name"])
        ax.annotate(s["name"], (s["cost_ratio"], s["recall"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=10)
    ax.set_xlabel("Share of turns rewritten (cost proxy)")
    ax.set_ylabel("Recall@10")
    ax.set_title("Performance-cost Pareto front")
    ax.grid(alpha=0.3)
    ax.legend()
    if save:
        path = os.path.join(config.FIGURES_DIR, "cost_performance.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path
    return fig


def fig_feature_importance(importance_dict, save=True):
    """importance_dict: {feature: coefficient}."""
    items = sorted(importance_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)
    feats = [k for k, _ in items]
    coefs = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2E86AB" if c >= 0 else "#A23B72" for c in coefs]
    ax.barh(range(len(coefs)), coefs, color=colors)
    ax.set_yticks(range(len(coefs)))
    ax.set_yticklabels(feats)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Logistic-regression coefficient (positive = rewriting helps)")
    ax.set_title("Feature discriminability")
    if save:
        path = os.path.join(config.FIGURES_DIR, "feature_importance.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path
    return fig