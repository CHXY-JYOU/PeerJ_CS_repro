# -*- coding: utf-8 -*-
"""Main entry point: pilot and full runs.

Usage:
    python run_pipeline.py --mode pilot   # 100 dialogues (500 queries), pipeline check
    python run_pipeline.py --mode full    # full set, 1,013 dialogues (5,065 queries)

Pipeline: load data -> compute the five features -> retrieve for R0/R1/R2 ->
build the delta labels -> train and evaluate the router -> compare the three
systems -> statistical tests -> tables and figures.

Nothing is pre-seeded: every number printed or written by this script comes
from the run itself.
"""


import argparse
import json

import os

# Optional: load a GTE-Qwen2 embedding model through ModelScope instead of the
# sentence-transformers path used by default.
# from modelscope import AutoModel, AutoTokenizer
# model_name = "Alibaba-NLP/gte-Qwen2-1.5B-instruct"
# model = AutoModel.from_pretrained(model_name)
# tokenizer = AutoTokenizer.from_pretrained(model_name)

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config, attributes, rewrite, retrieve, evaluate, routing, stats, visualize


def load_convs(mode, limit=0):
    convs = attributes.load_dataset()
    if limit and limit > 0:
        return convs[:limit]
    n = config.PILOT_DIALOGS if mode == "pilot" else config.FULL_DIALOGS
    return convs[:n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--retriever", choices=["dense", "bm25"], default="dense")
    parser.add_argument("--router", choices=["rule", "lr", "xgb"], default=config.ROUTER_TYPE)
    parser.add_argument("--rewrite", action="store_true",
                        help="first call the LLM API to fill the R1/R2 rewrite cache "
                             "(stored in outputs/rewrites.jsonl and reusable)")
    parser.add_argument("--limit", type=int, default=0,
                        help="only run the first N dialogues (debugging; 0 = use the mode preset)")
    args = parser.parse_args()
    mode = args.mode
    print(f"=== mode: {mode} | retriever: {args.retriever} | router: {args.router} ===")

    # 1) Load data
    convs = load_convs(mode, args.limit)
    laws = attributes.load_law_library()
    print(f"Dialogues: {len(convs)} | provisions: {len(laws)}")

    # 2) Retriever and feature computation
    retriever = retrieve.load_retriever(args.retriever, laws=laws)
    law_cats = attributes.build_law_categories(laws)

    # Feature embeddings are decoupled from the retrieval backend: the dense
    # retriever provides embed(); in BM25 mode a bge embedder is loaded
    # separately to compute topic shift.
    if hasattr(retriever, "embed"):
        attr_retriever = retriever
    else:
        print("[features] BM25 mode: loading a bge embedder separately for topic shift ...")
        attr_retriever = retrieve.load_retriever("dense", laws=laws)

    def embed_one(text):
        return attr_retriever.embed([text])[0]

    print("Computing query features (coreference / ellipsis / ambiguity / shift / turn) ...")
    rows = attributes.compute_attributes(convs, embed_one, retriever, law_cats)
    print(f"Features done: {len(rows)} queries")

    # 3) Retrieval for R0/R1/R2
    # R0 uses the original query; R1/R2 use rewritten queries (run rewrite_all
    # first, or rely on the shipped cache).
    if args.rewrite:
        print("Calling the LLM API to fill the R1/R2 rewrite cache (uncached items only) ...")
        rewrite.rewrite_all(convs, strategies=("r1", "r2"))
    print("Loading rewrites (R1/R2; the API is called if the cache is incomplete) ...")
    cache = rewrite.load_cache()
    for s in ("r1", "r2"):
        n_cached = sum(1 for k in cache if k[2] == s)
        print(f"  strategy {s}: {n_cached} cached")

    # Retrieval loop
    query_records = []  # each: {conv_id, turn, question, r0, r1, r2, attrs, retrieved_r*}
    for row in rows:
        cid, turn, q = row["conv_id"], row["turn"], row["question"]
        r1 = cache.get((cid, turn, "r1"), q)
        r2 = cache.get((cid, turn, "r2"), q)
        rec = {
            "conv_id": cid, "turn": turn, "question": q,
            "attrs": {k: row.get(k, 0.0) for k in routing.FEATURE_NAMES},
            "retrieved_r0": retriever.search(q, k=config.TOP_K),
            "retrieved_r1": retriever.search(r1, k=config.TOP_K),
            "retrieved_r2": retriever.search(r2, k=config.TOP_K),
        }
        query_records.append(rec)

    # 4) Retrieval metrics and delta labels
    relevant = evaluate.build_relevant_map(convs)
    per_query = {}
    for rec in query_records:
        key = (rec["conv_id"], rec["turn"])
        rel = relevant.get(key, [])
        metrics = {}
        for strat in ("r0", "r1", "r2"):
            metrics[strat] = {
                "recall@10": evaluate.recall_at_k(rec[f"retrieved_{strat}"], rel),
                "ndcg@10": evaluate.ndcg_at_k(rec[f"retrieved_{strat}"], rel),
            }
        per_query[key] = {
            "attrs": rec["attrs"],
            "r0": metrics["r0"], "r1": metrics["r1"], "r2": metrics["r2"],
            "delta_recall": metrics["r2"]["recall@10"] - metrics["r0"]["recall@10"],
            "delta_recall_r1": metrics["r1"]["recall@10"] - metrics["r0"]["recall@10"],
        }
        rec["delta_recall"] = per_query[key]["delta_recall"]

    # 5) Router: train / test
    X, meta = [], []
    y = []
    for rec in query_records:
        key = (rec["conv_id"], rec["turn"])
        X.append([rec["attrs"][f] for f in routing.FEATURE_NAMES])
        meta.append({"conv_id": rec["conv_id"], "turn": rec["turn"]})
        y.append(1.0 if rec["delta_recall"] > 0 else 0.0)
    X, y = __import__("numpy").asarray(X, dtype="float32"), __import__("numpy").asarray(y, dtype="float32")
    train_idx, test_idx = routing.dialogue_split(meta, seed=config.SEED)
    print(f"Dialogue-level split: {len(train_idx)} training queries / {len(test_idx)} test queries")

    router = routing.make_router(args.router)
    if isinstance(router, routing.LRRouter):
        router.fit(X[train_idx], y[train_idx])
        pred = router.predict(X[test_idx])
        proba = router.predict_proba(X[test_idx])[:, 1]
    else:
        pred = routing.apply_router(router, X[test_idx], [meta[i] for i in test_idx])
        proba = None

    # Routing quality on the test set
    r_metrics = routing.router_metrics(y[test_idx], pred, proba)
    print("Routing quality:", json.dumps(r_metrics, ensure_ascii=False))

    # 6) Three-system comparison (test set)
    # Sys-None: R0 everywhere; Sys-All: R2 everywhere; Sys-Router: route by pred.
    import numpy as np
    sys_metrics = {"none": [], "all": [], "router": []}
    for i, idx in enumerate(test_idx):
        rec = query_records[idx]
        key = (rec["conv_id"], rec["turn"])
        sys_metrics["none"].append(per_query[key]["r0"])
        sys_metrics["all"].append(per_query[key]["r2"])
        routed = per_query[key]["r2"] if pred[i] == 1 else per_query[key]["r0"]
        sys_metrics["router"].append(routed)

    # Align by dictionary (test_idx order is shared).
    sys_results = {}
    for sname in ("none", "all", "router"):
        sys_results[sname] = {
            (query_records[test_idx[i]]["conv_id"], query_records[test_idx[i]]["turn"]): m
            for i, m in enumerate(sys_metrics[sname])
        }

    # Pairwise comparison table
    paired_df = stats.summarize_paired(sys_results)
    print("\n=== Pairwise comparison (Wilcoxon + FDR) ===")
    print(paired_df.to_string(index=False))
    stats.save_table(paired_df, "overall_comparison.csv")

    # Strategy summary over all queries (the R0/R1/R2 main results table)
    strat_summary = {}
    for strat in ("r0", "r1", "r2"):
        recs = [per_query[k][strat] for k in per_query]
        strat_summary[strat] = {
            "n": len(recs),
            "mean_recall@10": float(np.mean([m["recall@10"] for m in recs])),
            "mean_ndcg@10": float(np.mean([m["ndcg@10"] for m in recs])),
        }
    strat_summary["r1"]["delta_recall@10"] = strat_summary["r1"]["mean_recall@10"] - strat_summary["r0"]["mean_recall@10"]
    strat_summary["r2"]["delta_recall@10"] = strat_summary["r2"]["mean_recall@10"] - strat_summary["r0"]["mean_recall@10"]
    strat_df = __import__("pandas").DataFrame(
        [{"strategy": s, **strat_summary[s]} for s in ("r0", "r1", "r2")])
    stats.save_table(strat_df, "strategy_summary.csv")
    print("\n=== Strategy summary (all queries) ===")
    print(strat_df.to_string(index=False))

    # 7) Feature importance (LR router)
    if isinstance(router, routing.LRRouter):
        imp = router.feature_importance()
        imp_df = __import__("pandas").DataFrame(
            [{"feature": k, "coef": v} for k, v in sorted(imp.items(), key=lambda kv: abs(kv[1]), reverse=True)])
        stats.save_table(imp_df, "feature_importance.csv")
        visualize.fig_feature_importance(imp)
        print("\nFeature importance:", json.dumps(imp, ensure_ascii=False))

    # 8) Figures
    systems_plot = [
        {"name": "Sys-None", "cost_ratio": 0.0, "recall": _mean_recall(sys_results["none"])},
        {"name": "Sys-All", "cost_ratio": 1.0, "recall": _mean_recall(sys_results["all"])},
        {"name": "Sys-Router", "cost_ratio": float(r_metrics["trigger_rate"]), "recall": _mean_recall(sys_results["router"])},
    ]
    visualize.fig_cost_performance(systems_plot)
    print("\nFigures saved to outputs/figures/")

    # 9) Run summary (all values come from this run)
    print("\n=== Summary ===")
    print(f"Test queries: {len(test_idx)} | trigger rate: {r_metrics['trigger_rate']:.3f}")
    print("Done. Tables in outputs/tables/, figures in outputs/figures/.")


def _mean_recall(metric_map):
    vals = [m.get("recall@10", 0.0) for m in metric_map.values()]
    return float(sum(vals) / len(vals)) if vals else 0.0


if __name__ == "__main__":
    main()