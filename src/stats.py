# -*- coding: utf-8 -*-
"""统计方案（四层）：
1) 配对 Wilcoxon + rank-biserial r（三系统两两比较）
2) Kruskal-Wallis + ε²（属性分档异质性）
3) LR 系数显著性（路由判别力）
4) Benjamini-Hochberg FDR 校正
输出结果表格到 outputs/tables/*.csv
"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

from . import config


# ============ 第 1 层：配对 Wilcoxon ============
def wilcoxon_paired(a, b, alternative="two-sided"):
    """a, b: 逐查询配对的指标序列。返回 (W, p, rank-biserial r)。"""
    if len(a) == 0 or len(b) == 0:
        return (np.nan, np.nan, np.nan)
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    d = a - b
    d = d[~np.isnan(d)]
    if len(d) < 5 or np.all(d == 0):
        return (np.nan, 1.0, 0.0)
    try:
        W, p = stats.wilcoxon(d, alternative=alternative)
    except ValueError:
        return (np.nan, 1.0, 0.0)
    n = len(d)
    r = W / (n * (n + 1) / 2) * 2 - 1  # rank-biserial 近似：r = 2W/(n(n+1)) - 1
    return (float(W), float(p), float(r))


# ============ 第 2 层：Kruskal-Wallis + ε² ============
def kruskal_eps2(groups):
    """groups: list of 数值序列（分档）。返回 (H, p, epsilon²)。"""
    valid = [np.asarray(g, dtype="float64")[~np.isnan(np.asarray(g, dtype="float64"))] for g in groups]
    valid = [g for g in valid if len(g) > 0]
    if len(valid) < 2:
        return (np.nan, 1.0, 0.0)
    H, p = stats.kruskal(*valid)
    n = sum(len(g) for g in valid)
    eps2 = (H - len(valid) + 1) / (n - len(valid)) if n > len(valid) else 0.0
    return (float(H), float(p), float(eps2))


# ============ 第 3 层：混合效应模型（对话级随机截距）============
def mixed_effect_delta(X, y, groups):
    """Δ ~ 属性 + 轮次 + (1|对话)。
    使用 statsmodels MixedLM（要求对话组样本足够）；不足时退化为 OLS。
    返回系数表 DataFrame。"""
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        df = pd.DataFrame(X, columns=config.FEATURE_NAMES)
        df["delta"] = y
        df["conv_id"] = groups
        df = df.dropna(subset=["delta"])
        if len(df) < 20 or df["conv_id"].nunique() < 5:
            raise ValueError("样本不足，退化 OLS")
        formula = "delta ~ " + " + ".join(config.FEATURE_NAMES)
        model = smf.mixedlm(formula, df, groups=df["conv_id"])
        result = model.fit(reml=False, maxiter=200)
        coef = result.params[1:]  # 去截距
        pvals = result.pvalues[1:]
        return pd.DataFrame({"coef": coef, "p": pvals, "significant": pvals < 0.05})
    except Exception as e:
        print(f"[stats] 混合效应不可用（{e}），退化 OLS")
        import statsmodels.api as sm
        df = pd.DataFrame(X, columns=config.FEATURE_NAMES)
        df["delta"] = y
        df = df.dropna(subset=["delta"])
        Xm = sm.add_constant(df[config.FEATURE_NAMES])
        result = sm.OLS(df["delta"], Xm).fit()
        coef = result.params[1:]
        pvals = result.pvalues[1:]
        return pd.DataFrame({"coef": coef, "p": pvals, "significant": pvals < 0.05})


# ============ 第 4 层：BH-FDR ============
def bh_fdr(pvals):
    """Benjamini-Hochberg FDR 校正，返回 q 值。"""
    pvals = np.asarray([p for p in pvals if not np.isnan(p)], dtype="float64")
    if len(pvals) == 0:
        return np.array([])
    order = np.argsort(pvals)
    ranked = pvals[order]
    n = len(pvals)
    raw = ranked * n / np.arange(1, n + 1)
    # BH adjusted p: q_i = min_{j >= i} (p_j * n / j)
    q = np.minimum.accumulate(raw[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    qvals = np.empty_like(pvals)
    qvals[order] = q
    return qvals


# ============ 汇总输出 ============
def save_table(df, name):
    path = os.path.join(config.TABLES_DIR, name)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[stats] 已保存表格: {path}")
    return path


def summarize_paired(results_dict, metric_keys=("recall@10", "ndcg@10")):
    """results_dict: {sys_name: {query_key: {metric: value}}}。
    返回三系统两两配对比较表。"""
    names = list(results_dict.keys())
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            common = set(results_dict[a]) & set(results_dict[b])
            for m in metric_keys:
                va = [results_dict[a][k].get(m, np.nan) for k in common]
                vb = [results_dict[b][k].get(m, np.nan) for k in common]
                W, p, r = wilcoxon_paired(va, vb)
                rows.append({"对比": f"{a} vs {b}", "指标": m, "n": len(common),
                             "W": W, "p": p, "rank_biserial_r": r})
    df = pd.DataFrame(rows)
    if len(df) > 0 and "p" in df:
        qvals = bh_fdr(df["p"].tolist())
        df["q(FDR)"] = qvals
    return df
