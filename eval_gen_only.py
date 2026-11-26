# -*- coding: utf-8 -*-
"""独立生成端评估（只读缓存，不调 API）：ROUGE-L / BLEU / 关键词准确率（必出），BERTScore（分批+截断保护）。

用法：
    D:\\anaconda202608\\python.exe -u eval_gen_only.py

输入：outputs/generations.jsonl（4,040 条全量缓存）+ LexRAG 专家标注
输出：outputs/tables/gen_summary.csv
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from src import config, attributes, stats
from src.evaluate import rouge_l, bleu, keyword_accuracy

GEN_CACHE_PATH = os.environ.get(
    "GEN_CACHE_PATH", os.path.join(config.RESULTS_DIR, "generations.jsonl")
)
FALLBACK_CACHE = os.path.join(config.PROJECT_ROOT, "data", "processed", "generations.jsonl")


def _cache_path():
    if os.path.exists(GEN_CACHE_PATH):
        return GEN_CACHE_PATH
    if os.path.exists(FALLBACK_CACHE):
        return FALLBACK_CACHE
    raise FileNotFoundError(
        f"缺少生成缓存：{GEN_CACHE_PATH} 或 {FALLBACK_CACHE}；"
        "请先运行 gen_evaluation.py 或用 scripts/run_all.py --reuse-generated"
    )


def main():
    # 1) 读生成缓存
    cache = {}
    with open(_cache_path(), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            cache[(d["conv_id"], d["turn"], d["strategy"])] = d["response"]
    print(f"生成缓存: {len(cache)} 条")

    # 2) 参考标注
    convs = attributes.load_dataset()
    ref_map = {}
    for conv in convs:
        cid = conv.get("id", conv.get("conv_id", ""))
        for t, rnd in enumerate(conv.get("rounds", []), start=1):
            ref_map[(cid, t)] = (rnd.get("answer", ""), rnd.get("keyword", []))
    print(f"参考标注: {len(ref_map)} 条")

    # 3) 按策略收集样本
    samples = {"r0": [], "r1": [], "r2": [], "router": []}
    for (cid, turn, strat), resp in cache.items():
        if strat not in samples:
            continue
        ref, kw = ref_map.get((cid, turn), ("", []))
        samples[strat].append((resp, ref, kw))
    for s in samples:
        print(f"  策略 {s}: {len(samples[s])} 条")

    # 4) 本地指标（秒级）
    print("计算 ROUGE-L / BLEU / 关键词准确率 ...")
    results = {}
    for strat, items in samples.items():
        results[strat] = {"rouge_l": [], "bleu": [], "kw_acc": []}
        for resp, ref, kw in items:
            results[strat]["rouge_l"].append(rouge_l(resp, ref))
            results[strat]["bleu"].append(bleu(resp, ref))
            results[strat]["kw_acc"].append(keyword_accuracy(resp, kw))
        print(f"  {strat}: rouge={np.mean(results[strat]['rouge_l']):.4f} bleu={np.mean(results[strat]['bleu']):.4f} kw={np.mean(results[strat]['kw_acc']):.4f}")

    # 5) BERTScore（分批 + 截断保护；用本地 bert-base-chinese 离线模式，避免网络抖动）
    print("计算 BERTScore（本地 bert-base-chinese 离线，分批截断）...")
    try:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from bert_score import score as bscore
        CHUNK = 16
        for strat, items in samples.items():
            bs_vals = []
            for i in range(0, len(items), CHUNK):
                chunk = items[i:i + CHUNK]
                cr = [r[:256] for r, _, _ in chunk]  # 截断防超长
                cf = [f[:256] for _, f, _ in chunk]
                t0 = time.time()
                try:
                    _, _, F1 = bscore(cr, cf, lang="zh", model_type="bert-base-chinese",
                                      idf=False, rescale_with_baseline=False,
                                      verbose=False, batch_size=CHUNK)
                    bs_vals.extend([float(x) for x in F1])
                except Exception as e:
                    print(f"[warn] {strat} 分块 {i} 失败: {e}")
                    bs_vals.extend([None] * len(chunk))
                if (i // CHUNK) % 8 == 0:
                    print(f"  {strat} BERTScore 进度 {i}/{len(items)}（最近一批 {time.time()-t0:.1f}s）")
            results[strat]["bertscore"] = [v for v in bs_vals if v is not None]
            print(f"  {strat}: bertscore={np.mean(results[strat]['bertscore']):.4f} (n={len(results[strat]['bertscore'])})")
    except Exception as e:
        print(f"[warn] BERTScore 整体不可用: {e}")
        for strat in samples:
            results[strat]["bertscore"] = []

    # 6) 汇总表
    rows = []
    for strat in ("r0", "r1", "r2", "router"):
        m = results[strat]
        row = {"strategy": strat, "n": len(m["rouge_l"])}
        for metric in ("rouge_l", "bleu", "kw_acc"):
            row[metric] = round(float(np.mean(m[metric])), 4) if m[metric] else None
        row["bertscore"] = round(float(np.mean(m["bertscore"])), 4) if m["bertscore"] else None
        rows.append(row)
        print(row)
    df = __import__("pandas").DataFrame(rows)
    stats.save_table(df, "gen_summary.csv")
    print("\n完成。表格: outputs/tables/gen_summary.csv")


if __name__ == "__main__":
    main()
