# -*- coding: utf-8 -*-
"""主入口：pilot / full 两档运行。
用法：
    python run_pipeline.py --mode pilot   # 100 对话（500 查询），验证管线
    python run_pipeline.py --mode full    # 全量 1,013 对话（5,065 查询）

流程：加载数据 → 计算五属性 → R0/R1/R2 检索 → 构造 Δ 标签 → 训练/评估路由 →
      三系统对比 → 统计 → 表格与图。
未跑实验前，本脚本输出全部以真实运行结果为准，不预置任何数字。
"""


import argparse
import json

import os

# from modelscope import AutoModel, AutoTokenizer
# model_name = "Alibaba-NLP/gte-Qwen2-1.5B-instruct"
# model = AutoModel.from_pretrained(model_name)
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# print("魔搭加载完成")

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
                        help="先调用 LLM API 生成 R1/R2 改写缓存（结果存 outputs/rewrites.jsonl，可复用）")
    parser.add_argument("--limit", type=int, default=0, help="仅跑前 N 段对话（调试用，0=按 mode 档位）")
    args = parser.parse_args()
    mode = args.mode
    print(f"=== 实验模式: {mode} | 检索器: {args.retriever} | 路由: {args.router} ===")

    # 1) 数据加载
    convs = load_convs(mode, args.limit)
    laws = attributes.load_law_library()
    print(f"对话: {len(convs)} 段 | 法条: {len(laws)} 条")

    # 2) 检索器与属性计算
    retriever = retrieve.load_retriever(args.retriever, laws=laws)
    law_cats = attributes.build_law_categories(laws)

    # 属性嵌入与检索器解耦：dense 检索器自带 embed；BM25 模式单独加载 bge 计算话题跳转
    if hasattr(retriever, "embed"):
        attr_retriever = retriever
    else:
        print("[属性] BM25 模式：单独加载 bge 嵌入器计算话题跳转 ...")
        attr_retriever = retrieve.load_retriever("dense", laws=laws)

    def embed_one(text):
        return attr_retriever.embed([text])[0]

    print("计算查询属性（指代/省略/歧义/跳转/轮次）...")
    rows = attributes.compute_attributes(convs, embed_one, retriever, law_cats)
    print(f"属性完成: {len(rows)} 条查询")

    # 3) R0/R1/R2 检索
    # R0: 原查询；R1/R2: 改写查询（改写可先跑 rewrite_all 或加载缓存）
    if args.rewrite:
        print("调用 LLM API 生成 R1/R2 改写缓存（仅未缓存项）...")
        rewrite.rewrite_all(convs, strategies=("r1", "r2"))
    print("加载改写结果（R1/R2；若缓存缺失将调用 API）...")
    cache = rewrite.load_cache()
    for s in ("r1", "r2"):
        n_cached = sum(1 for k in cache if k[2] == s)
        print(f"  策略 {s}: 缓存 {n_cached} 条")

    # 检索主循环
    query_records = []  # 每条: {conv_id, turn, question, r0, r1, r2, attrs, retrieved_r0, retrieved_r1, retrieved_r2}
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

    # 4) 检索指标与 Δ 标签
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

    # 5) 路由：训练/测试
    X, meta = [], []
    y = []
    for rec in query_records:
        key = (rec["conv_id"], rec["turn"])
        X.append([rec["attrs"][f] for f in routing.FEATURE_NAMES])
        meta.append({"conv_id": rec["conv_id"], "turn": rec["turn"]})
        y.append(1.0 if rec["delta_recall"] > 0 else 0.0)
    X, y = __import__("numpy").asarray(X, dtype="float32"), __import__("numpy").asarray(y, dtype="float32")
    train_idx, test_idx = routing.dialogue_split(meta, seed=config.SEED)
    print(f"对话级划分: 训练 {len(train_idx)} 查询 / 测试 {len(test_idx)} 查询")

    router = routing.make_router(args.router)
    if isinstance(router, routing.LRRouter):
        router.fit(X[train_idx], y[train_idx])
        pred = router.predict(X[test_idx])
        proba = router.predict_proba(X[test_idx])[:, 1]
    else:
        pred = routing.apply_router(router, X[test_idx], [meta[i] for i in test_idx])
        proba = None

    # 路由质量（测试集）
    r_metrics = routing.router_metrics(y[test_idx], pred, proba)
    print("路由质量:", json.dumps(r_metrics, ensure_ascii=False))

    # 6) 三系统对比（测试集）
    # Sys-None: 全走 R0；Sys-All: 全走 R2；Sys-Router: 按 pred 路由
    import numpy as np
    sys_metrics = {"none": [], "all": [], "router": []}
    for i, idx in enumerate(test_idx):
        rec = query_records[idx]
        key = (rec["conv_id"], rec["turn"])
        sys_metrics["none"].append(per_query[key]["r0"])
        sys_metrics["all"].append(per_query[key]["r2"])
        routed = per_query[key]["r2"] if pred[i] == 1 else per_query[key]["r0"]
        sys_metrics["router"].append(routed)

    # 用字典对齐（test_idx 顺序一致）
    sys_results = {}
    for sname in ("none", "all", "router"):
        sys_results[sname] = {
            (query_records[test_idx[i]]["conv_id"], query_records[test_idx[i]]["turn"]): m
            for i, m in enumerate(sys_metrics[sname])
        }

    # 配对比较表
    paired_df = stats.summarize_paired(sys_results)
    print("\n=== 配对比较（Wilcoxon + FDR）===")
    print(paired_df.to_string(index=False))
    stats.save_table(paired_df, "overall_comparison.csv")

    # 策略汇总（全量查询：论文1 的 R0/R1/R2 主结果表）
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
    print("\n=== 策略汇总（全量查询）===")
    print(strat_df.to_string(index=False))

    # 7) 特征重要性（LR 版）
    if isinstance(router, routing.LRRouter):
        imp = router.feature_importance()
        imp_df = __import__("pandas").DataFrame(
            [{"feature": k, "coef": v} for k, v in sorted(imp.items(), key=lambda kv: abs(kv[1]), reverse=True)])
        stats.save_table(imp_df, "feature_importance.csv")
        visualize.fig_feature_importance(imp)
        print("\n特征重要性:", json.dumps(imp, ensure_ascii=False))

    # 8) 出图
    systems_plot = [
        {"name": "Sys-None", "cost_ratio": 0.0, "recall": _mean_recall(sys_results["none"])},
        {"name": "Sys-All", "cost_ratio": 1.0, "recall": _mean_recall(sys_results["all"])},
        {"name": "Sys-Router", "cost_ratio": float(r_metrics["trigger_rate"]), "recall": _mean_recall(sys_results["router"])},
    ]
    visualize.fig_cost_performance(systems_plot)
    print("\n图已保存至 outputs/figures/")

    # 9) 结果摘要（不预置数字，全为真实输出）
    print("\n=== 摘要 ===")
    print(f"测试查询数: {len(test_idx)} | 触发率: {r_metrics['trigger_rate']:.3f}")
    print("完成。表格在 outputs/tables/，图在 outputs/figures/。")


def _mean_recall(metric_map):
    vals = [m.get("recall@10", 0.0) for m in metric_map.values()]
    return float(sum(vals) / len(vals)) if vals else 0.0


if __name__ == "__main__":
    main()
