# -*- coding: utf-8 -*-
"""Statistical analysis (four layers):
1) paired Wilcoxon tests with the rank-biserial effect size (pairwise system
   comparisons);
2) Kruskal-Wallis with epsilon-squared (heterogeneity across feature bins);
3) significance of the logistic-regression coefficients (routing
   discriminability);
4) Benjamini-Hochberg FDR correction.

Result tables are written to outputs/tables/*.csv.
"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

from . import config

FEATURE_NAMES = ["coref", "ellip", "ambig", "shift", "turn"]


# ============ Layer 1: paired Wilcoxon ============
def wilcoxon_paired(a, b, alternative="two-sided"):
    """a, b: per-query paired metric sequences.

    Returns (W, p, rank-biserial r).
    """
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
    r = W / (n * (n + 1) / 2) * 2 - 1  # rank-biserial approximation: r = 2W/(n(n+1)) - 1
    return (float(W), float(p), float(r))


# ============ Layer 2: Kruskal-Wallis + epsilon-squared ============
def kruskal_eps2(groups):
    """groups: list of numeric sequences (one per bin).

    Returns (H, p, epsilon-squared).
    """
    valid = [np.asarray(g, dtype="float64")[~np.isnan(np.asarray(g, dtype="float64"))] for g in groups]
    valid = [g for g in valid if len(g) > 0]
    if len(valid) < 2:
        return (np.nan, 1.0, 0.0)
    H, p = stats.kruskal(*valid)
    n = sum(len(g) for g in valid)
    eps2 = (H - len(valid) + 1) / (n - len(valid)) if n > len(valid) else 0.0
    return (float(H), float(p), float(eps2))


# ============ Layer 3: mixed-effects model (random intercept per dialogue) ====
def mixed_effect_delta(X, y, groups):
    """delta ~ features + turn + (1 | dialogue).

    Uses statsmodels MixedLM, which requires enough samples per dialogue group;
    when the data are too sparse the fit degrades to OLS. Returns a coefficient
    table as a DataFrame.
    """
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        df = pd.DataFrame(X, columns=FEATURE_NAMES)
        df["delta"] = y
        df["conv_id"] = groups
        df = df.dropna(subset=["delta"])
        if len(df) < 20 or df["conv_id"].nunique() < 5:
            raise ValueError("insufficient samples, falling back to OLS")
        formula = "delta ~ " + " + ".join(FEATURE_NAMES)
        model = smf.mixedlm(formula, df, groups=df["conv_id"])
        result = model.fit(reml=False, maxiter=200)
        coef = result.params[1:]  # drop the intercept
        pvals = result.pvalues[1:]
        return pd.DataFrame({"coef": coef, "p": pvals, "significant": pvals < 0.05})
    except Exception as e:
        print(f"[stats] Mixed model unavailable ({e}); falling back to OLS")
        import statsmodels.api as sm
        df = pd.DataFrame(X, columns=FEATURE_NAMES)
        df["delta"] = y
        df = df.dropna(subset=["delta"])
        Xm = sm.add_constant(df[FEATURE_NAMES])
        result = sm.OLS(df["delta"], Xm).fit()
        coef = result.params[1:]
        pvals = result.pvalues[1:]
        return pd.DataFrame({"coef": coef, "p": pvals, "significant": pvals < 0.05})


# ============ Layer 4: BH-FDR ============
def bh_fdr(pvals):
    """Benjamini-Hochberg FDR correction; returns q values."""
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


# ============ Summary output ============
def save_table(df, name):
    path = os.path.join(config.TABLES_DIR, name)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[stats] Table saved: {path}")
    return path


def summarize_paired(results_dict, metric_keys=("recall@10", "ndcg@10")):
    """results_dict: {system_name: {query_key: {metric: value}}}.

    Returns a pairwise comparison table across systems.
    """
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
                rows.append({"comparison": f"{a} vs {b}", "metric": m, "n": len(common),
                             "W": W, "p": p, "rank_biserial_r": r})
    df = pd.DataFrame(rows)
    if len(df) > 0 and "p" in df:
        qvals = bh_fdr(df["p"].tolist())
        df["q(FDR)"] = qvals
    return df