# -*- coding: utf-8 -*-
"""Feature ablation and uninformative baselines (safe mode, v2).

1) Recompute dense retrieval offline (cached provision vectors, rewrites.jsonl
   and the local bge model) to reproduce the reference numbers exactly; the
   per-query result is cached to cache/per_query_dense.npz so that reruns need
   no retrieval.
2) If the reproduction check fails, the script aborts without writing any
   table. If it passes, it writes:
   - three-system test-set ground truth (Recall@10 and nDCG@10 for Sys-None,
     Sys-All and Sys-Router);
   - the full-feature LR baseline plus leave-one-out feature ablation;
   - the rule-based routing control and the random-trigger control (analytic
     expectation at the same trigger rate plus 100 resamples).
Output: outputs/tables/ablation.csv, ablation_random.csv, ablation_systems.csv
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import config, attributes, rewrite, retrieve, evaluate, routing, stats

CACHE_NPZ = os.environ.get(
    "ABLATION_CACHE", os.path.join(config.PROJECT_ROOT, "cache", "per_query_dense.npz")
)
FALLBACK_NPZ = os.path.join(config.PROJECT_ROOT, "data", "processed", "per_query_dense.npz")


def load_or_compute():
    """Return (keys, attrs, r0, r2, delta, r0_ndcg, r2_ndcg, r0_ids, r2_ids)."""
    path = CACHE_NPZ if os.path.exists(CACHE_NPZ) else FALLBACK_NPZ
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        keys = [(int(a), int(b)) for a, b in zip(z["conv_id"], z["turn"])]
        print(f"== Loading per-query cache: {path} ({len(keys)} rows) ==", flush=True)
        return (keys, z["attrs"], z["r0"], z["r2"], z["delta"],
                z["r0_ndcg"], z["r2_ndcg"], z["r0_ids"], z["r2_ids"])

    print("== Loading data ==", flush=True)
    convs = attributes.load_dataset()
    laws = attributes.load_law_library()
    print(f"Dialogues: {len(convs)} | provisions: {len(laws)}", flush=True)
    retriever = retrieve.load_retriever("dense", laws=laws)
    law_cats = attributes.build_law_categories(laws)
    print("== Computing features ==", flush=True)
    rows = attributes.compute_attributes(convs, lambda t: retriever.embed([t])[0], retriever, law_cats)
    cache = rewrite.load_cache()
    relevant = evaluate.build_relevant_map(convs)

    print("== R0/R2 retrieval ==", flush=True)
    keys, attrs_list, r0_list, r2_list, d_list = [], [], [], [], []
    r0n, r2n, r0ids, r2ids = [], [], [], []
    for row in rows:
        cid, turn, q = row["conv_id"], row["turn"], row["question"]
        r2 = cache.get((cid, turn, "r2"), q)
        rel = relevant.get((cid, turn), [])
        r0_ret = retriever.search(q, k=config.TOP_K)
        r2_ret = retriever.search(r2, k=config.TOP_K)
        keys.append((cid, turn))
        attrs_list.append([row.get(f, 0.0) for f in routing.FEATURE_NAMES])
        r0_list.append(evaluate.recall_at_k(r0_ret, rel))
        r2_list.append(evaluate.recall_at_k(r2_ret, rel))
        d_list.append(evaluate.recall_at_k(r2_ret, rel) - evaluate.recall_at_k(r0_ret, rel))
        r0n.append(evaluate.ndcg_at_k(r0_ret, rel))
        r2n.append(evaluate.ndcg_at_k(r2_ret, rel))
        r0ids.append(r0_ret[:config.TOP_K])
        r2ids.append(r2_ret[:config.TOP_K])

    np.savez(CACHE_NPZ,
             conv_id=np.asarray([k[0] for k in keys], dtype="int32"),
             turn=np.asarray([k[1] for k in keys], dtype="int32"),
             attrs=np.asarray(attrs_list, dtype="float32"),
             r0=np.asarray(r0_list, dtype="float32"),
             r2=np.asarray(r2_list, dtype="float32"),
             delta=np.asarray(d_list, dtype="float32"),
             r0_ndcg=np.asarray(r0n, dtype="float32"),
             r2_ndcg=np.asarray(r2n, dtype="float32"),
             r0_ids=np.asarray(r0ids, dtype="int32"),
             r2_ids=np.asarray(r2ids, dtype="int32"))
    print(f"== Per-query cache saved: {CACHE_NPZ} ==", flush=True)
    return (keys, np.asarray(attrs_list, dtype="float32"),
            np.asarray(r0_list, dtype="float32"), np.asarray(r2_list, dtype="float32"),
            np.asarray(d_list, dtype="float32"), np.asarray(r0n, dtype="float32"),
            np.asarray(r2n, dtype="float32"), np.asarray(r0ids, dtype="int32"),
            np.asarray(r2ids, dtype="int32"))


keys, attrs, r0_all, r2_all, delta_all, r0_ndcg, r2_ndcg, _, _ = load_or_compute()
r0_all = r0_all.astype("float64")
r2_all = r2_all.astype("float64")
delta_all = delta_all.astype("float64")
r0_ndcg = r0_ndcg.astype("float64")
r2_ndcg = r2_ndcg.astype("float64")
X = np.asarray(attrs, dtype="float32")
y = np.asarray([1.0 if d > 0 else 0.0 for d in delta_all], dtype="float32")
meta = [{"conv_id": k[0], "turn": k[1]} for k in keys]
train_idx, test_idx = routing.dialogue_split(meta, seed=config.SEED)
print(f"Train {len(train_idx)} / test {len(test_idx)}", flush=True)

# ---------- Reproduction check (abort on failure) ----------
mean_r0, mean_r2 = float(r0_all.mean()), float(r2_all.mean())
print(f"Reproduction check: R0 {mean_r0:.5f} (expected 0.29875) | R2 {mean_r2:.5f} (expected 0.35049) | test {len(test_idx)}", flush=True)
if not (abs(mean_r0 - 0.298747) < 0.001 and abs(mean_r2 - 0.350488) < 0.001 and len(test_idx) == 1010):
    print("!! Reproduction failed: values differ from the reference tables; aborting without writing any ablation table", flush=True)
    sys.exit(1)

# ---------- Three systems: test-set ground truth ----------
sys_none_r, sys_all_r = float(r0_all[test_idx].mean()), float(r2_all[test_idx].mean())
sys_none_n, sys_all_n = float(r0_ndcg[test_idx].mean()), float(r2_ndcg[test_idx].mean())
print(f"[three systems, test set] Sys-None Recall@10 {sys_none_r:.4f} / nDCG {sys_none_n:.4f}", flush=True)
print(f"[three systems, test set] Sys-All  Recall@10 {sys_all_r:.4f} / nDCG {sys_all_n:.4f}", flush=True)


# ---------- Generic router evaluation ----------
def evaluate_router(proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    yt = y[test_idx]
    routed = np.where(pred == 1, r2_all[test_idx], r0_all[test_idx])
    routed_ndcg = np.where(pred == 1, r2_ndcg[test_idx], r0_ndcg[test_idx])
    auc = float(np.nan)
    brier = float(np.nan)
    if len(set(yt.tolist())) > 1:
        from sklearn.metrics import roc_auc_score, brier_score_loss
        auc = float(roc_auc_score(yt, proba))
        brier = float(brier_score_loss(yt, proba))
    n_trigger = int(pred.sum())
    hit = float(sum(1 for t, p in zip(yt, pred) if p == 1 and t == 1)) / n_trigger if n_trigger else float("nan")
    miss = float(sum(1 for t, p in zip(yt, pred) if p == 0 and t == 1)) / (len(yt) - n_trigger) if len(yt) - n_trigger else float("nan")
    W, p, r = stats.wilcoxon_paired(routed, r2_all[test_idx])
    return {
        "trigger": float(n_trigger) / len(yt),
        "auc": auc,
        "brier": brier,
        "hit": hit,
        "miss": miss,
        "recall": float(routed.mean()),
        "ndcg": float(routed_ndcg.mean()),
        "retention": float(routed.mean()) / float(r2_all[test_idx].mean()),
        "p_vs_all": p,
    }


def fit_lr(feat_cols):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced")
    m.fit(X[train_idx][:, feat_cols], y[train_idx])
    proba = m.predict_proba(X[test_idx][:, feat_cols])[:, 1]
    coef = {routing.FEATURE_NAMES[i]: float(c) for i, c in zip(feat_cols, m.coef_[0])}
    return proba, coef


print("== Full-feature LR (reproduction check) ==", flush=True)
proba_full, coef_full = fit_lr(list(range(5)))
m_full = evaluate_router(proba_full)
print(json.dumps({"trigger": round(m_full["trigger"], 4), "auc": round(m_full["auc"], 4),
                  "recall": round(m_full["recall"], 4), "ndcg": round(m_full["ndcg"], 4),
                  "p_vs_all": round(m_full["p_vs_all"], 4)}, ensure_ascii=False), flush=True)
print("coef:", {k: round(v, 4) for k, v in coef_full.items()}, flush=True)
if not (abs(m_full["trigger"] - 0.474) < 0.02 and abs(m_full["auc"] - 0.630) < 0.02):
    print("!! Full-feature LR reproduction failed; aborting", flush=True)
    sys.exit(1)

# ---------- Feature ablation (leave-one-out) ----------
print("== Feature ablation ==", flush=True)
ablation_rows = []
full_auc = m_full["auc"]
for drop in ["none", "shift", "coref", "ambig", "ellip", "turn"]:
    if drop == "none":
        cols = list(range(5))
        proba, coef = proba_full, coef_full
        m = m_full
        label = "all features (full)"
    else:
        di = routing.FEATURE_NAMES.index(drop)
        cols = [i for i in range(5) if i != di]
        proba, coef = fit_lr(cols)
        m = evaluate_router(proba)
        label = f"w/o {drop}"
    ablation_rows.append({
        "config": label,
        "features": "+".join(routing.FEATURE_NAMES[i] for i in cols),
        "auc": round(m["auc"], 4),
        "delta_auc": round(m["auc"] - full_auc, 4),
        "trigger": round(m["trigger"], 4),
        "recall@10": round(m["recall"], 4),
        "retention_vs_all": round(m["retention"], 4),
        "p_vs_all": round(m["p_vs_all"], 4),
    })
    print(label, ablation_rows[-1], flush=True)

import pandas as pd
ablation_df = pd.DataFrame(ablation_rows)
stats.save_table(ablation_df, "ablation.csv")

# ---------- Three-system test-set table ----------
routed_full = np.where((proba_full >= 0.5).astype(int) == 1, r2_all[test_idx], r0_all[test_idx])
routed_full_ndcg = np.where((proba_full >= 0.5).astype(int) == 1, r2_ndcg[test_idx], r0_ndcg[test_idx])
sys_df = pd.DataFrame([
    {"system": "Sys-None", "recall@10": round(sys_none_r, 4), "ndcg@10": round(sys_none_n, 4), "trigger": 0.0},
    {"system": "Sys-All", "recall@10": round(sys_all_r, 4), "ndcg@10": round(sys_all_n, 4), "trigger": 1.0},
    {"system": "Sys-Router", "recall@10": round(m_full["recall"], 4), "ndcg@10": round(m_full["ndcg"], 4),
     "trigger": round(m_full["trigger"], 4)},
])
stats.save_table(sys_df, "ablation_systems.csv")
print(sys_df.to_string(index=False), flush=True)

# ---------- Rule-based routing control ----------
print("== Rule-based routing control ==", flush=True)
rule = routing.RuleRouter()
pred_rule = np.asarray([rule.predict(x) for x in X[test_idx]], dtype=int)
yt = y[test_idx]
routed_rule = np.where(pred_rule == 1, r2_all[test_idx], r0_all[test_idx])
W, p_rule, _ = stats.wilcoxon_paired(routed_rule, r2_all[test_idx])
rule_res = {
    "config": "rule-based routing",
    "trigger": round(float(pred_rule.mean()), 4),
    "recall@10": round(float(routed_rule.mean()), 4),
    "retention_vs_all": round(float(routed_rule.mean()) / float(r2_all[test_idx].mean()), 4),
    "p_vs_all": round(p_rule, 4),
}
print("rule:", rule_res, flush=True)
if not (abs(rule_res["trigger"] - 0.695) < 0.02 and abs(rule_res["p_vs_all"] - 0.379) < 0.02):
    print("!! Rule-based routing did not reproduce the reference values (69.5% / 0.379); check the RuleRouter thresholds", flush=True)

# ---------- Random-trigger control at the full-feature LR trigger rate (47.4%) ----------
# Semantics: the trigger rate matches the LR router (47.4%) but the choice of
# which queries trigger carries no information (random selection); untriggered
# queries use R0 and triggered queries use R2, exactly as with the LR router.
print("== Random-trigger control ==", flush=True)
n_test = len(test_idx)
k_trigger = int(round(m_full["trigger"] * n_test))
p_sel = k_trigger / n_test
r0_t = r0_all[test_idx]
r2_t = r2_all[test_idx]
expected_recall = float(p_sel * r2_t.mean() + (1 - p_sel) * r0_t.mean())
expected_retention = expected_recall / float(r2_t.mean())
rng = np.random.RandomState(42)
samples = []
for _ in range(100):
    chosen = rng.choice(n_test, size=k_trigger, replace=False)
    routed = r0_t.copy()
    routed[chosen] = r2_t[chosen]
    samples.append(routed.mean())
samples = np.asarray(samples)
random_rows = pd.DataFrame([
    {"baseline": "random triggering (analytic expectation)",
     "trigger": round(p_sel, 4), "recall@10": round(expected_recall, 4),
     "retention_vs_all": round(expected_retention, 4), "note": "same trigger rate as LR router, no attribution signal"},
    {"baseline": "random triggering (100 resamples, mean±std)",
     "trigger": round(p_sel, 4),
     "recall@10": f"{samples.mean():.4f}±{samples.std():.4f}",
     "retention_vs_all": f"{samples.mean()/float(r2_t.mean()):.4f}±{samples.std()/float(r2_t.mean()):.4f}",
     "note": "seed=42"},
    {"baseline": "LR router (full features)",
     "trigger": round(m_full["trigger"], 4), "recall@10": round(m_full["recall"], 4),
     "retention_vs_all": round(m_full["retention"], 4), "note": "attribution-driven"},
])
stats.save_table(random_rows, "ablation_random.csv")

print("\n==== Done ====", flush=True)
print(ablation_df.to_string(index=False), flush=True)
print(random_rows.to_string(index=False), flush=True)
