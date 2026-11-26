# -*- coding: utf-8 -*-
"""可视化：matplotlib 出图（存 figures/）。
图 1：路由 vs 全量改写的 Δ 按属性档位散点
图 2：性能-成本帕累托
图 3：特征重要性条形图
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config

# 中文字体（Windows 可用 SimHei）
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def fig_router_gain(rows, save=True):
    """rows: list of dict {attr_bin, sys, delta}。箱线/散点：各属性档位下路由 vs 全量。"""
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, sys_name in enumerate(df["sys"].unique()):
        sub = df[df["sys"] == sys_name]
        bins = sorted(sub["attr_bin"].unique())
        means = [sub[sub["attr_bin"] == b]["delta"].mean() for b in bins]
        ax.plot(range(len(bins)), means, marker="o", label=sys_name)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"Q{int(b)}" for b in bins])
    ax.set_xlabel("属性分档（低→高）")
    ax.set_ylabel("平均 Δ (Recall@10)")
    ax.set_title("路由改写 vs 全量改写：按属性档位的增益对比")
    ax.legend()
    ax.grid(alpha=0.3)
    if save:
        path = os.path.join(config.FIGURES_DIR, "router_gain_scatter.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path
    return fig


def fig_cost_performance(systems, save=True):
    """systems: list of dict {name, cost_ratio, recall}。帕累托图。"""
    fig, ax = plt.subplots(figsize=(8, 5))
    for s in systems:
        ax.scatter(s["cost_ratio"], s["recall"], s=90, label=s["name"])
        ax.annotate(s["name"], (s["cost_ratio"], s["recall"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=10)
    ax.set_xlabel("改写调用比例（成本代理）")
    ax.set_ylabel("Recall@10")
    ax.set_title("性能-成本帕累托前沿")
    ax.grid(alpha=0.3)
    ax.legend()
    if save:
        path = os.path.join(config.FIGURES_DIR, "cost_performance.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path
    return fig


def fig_feature_importance(importance_dict, save=True):
    """importance_dict: {feature: coef}。"""
    items = sorted(importance_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)
    feats = [k for k, _ in items]
    coefs = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2E86AB" if c >= 0 else "#A23B72" for c in coefs]
    ax.barh(range(len(coefs)), coefs, color=colors)
    ax.set_yticks(range(len(coefs)))
    ax.set_yticklabels(feats)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("LR 系数（正=改写更有益）")
    ax.set_title("属性判别力排序")
    if save:
        path = os.path.join(config.FIGURES_DIR, "feature_importance.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path
    return fig
