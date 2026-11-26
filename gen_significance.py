# -*- coding: utf-8 -*-
"""生成端配对显著性检验：R1/R2/Router vs R0（以及 R2 vs R1），4 指标配对 Wilcoxon + FDR。

用法：D:\\anaconda202608\\python.exe -u gen_significance.py
输出：outputs/tables/gen_significance.csv + 控制台表格
"""
import json
import os
import sys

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
METRICS = ("rouge_l", "bleu", "bertscore", "kw_acc")


def main():
    # 读缓存
    cache = {}
    with open(_cache_path(), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            cache[(d["conv_id"], d["turn"], d["strategy"])] = d["response"]
    print(f"生成缓存: {len(cache)} 条")

    convs = attributes.load_dataset()
    ref_map = {}
    for conv in convs:
        cid = conv.get("id", conv.get("conv_id", ""))
        for t, rnd in enumerate(conv.get("rounds", []), start=1):
            ref_map[(cid, t)] = (rnd.get("answer", ""), rnd.get("keyword", []))

    # 逐条算 4 指标
    metrics = {}
    for (cid, turn, strat), resp in cache.items():
        if strat not in ("r0", "r1", "r2", "router"):
            continue
        ref, kw = ref_map.get((cid, turn), ("", []))
        m = {
            "rouge_l": rouge_l(resp, ref),
            "bleu": bleu(resp, ref),
            "kw_acc": keyword_accuracy(resp, kw),
        }
        metrics[(cid, turn, strat)] = m

    # BERTScore（本地离线，分批）
    os.environ["HF_HUB_OFFLINE"] = "1"
    from bert_score import score as bscore
    CHUNK = 16
    for strat in ("r0", "r1", "r2", "router"):
        keys = [k for k in metrics if k[2] == strat]
        if not keys:
            continue
        for i in range(0, len(keys), CHUNK):
            ck = keys[i:i + CHUNK]
            cr = [cache[k][:256] for k in ck]
            cf = [ref_map[(k[0], k[1])][0][:256] for k in ck]
            try:
                _, _, F1 = bscore(cr, cf, lang="zh", model_type="bert-base-chinese",
                                  idf=False, rescale_with_baseline=False, verbose=False,
                                  batch_size=CHUNK)
                for k, f1 in zip(ck, F1):
                    metrics[k]["bertscore"] = float(f1)
            except Exception as e:
                print(f"[warn] {strat} 分块 {i} 失败: {e}")
    print("指标计算完成")

    # 配对 Wilcoxon：同一 (cid, turn) 上 A vs B 的逐条差值
    def paired(a, b):
        """a/b: 策略名 → 返回 {metric: p}，配对样本 (cid,turn) 交集"""
        keys_a = {k[:2] for k in metrics if k[2] == a}
        keys_b = {k[:2] for k in metrics if k[2] == b}
        common = sorted(keys_a & keys_b)
        out = {}
        for m in METRICS:
            xs_a = [metrics[(k[0], k[1], a)][m] for k in common]
            xs_b = [metrics[(k[0], k[1], b)][m] for k in common]
            keep = [(x, y) for x, y in zip(xs_a, xs_b) if x is not None and y is not None]
            if len(keep) >= 10 and np.std([x - y for x, y in keep]) > 0:
                _, p, _ = stats.wilcoxon_paired([x for x, _ in keep], [y for _, y in keep])
                out[m] = float(p)
            else:
                out[m] = None
        return out, len(common)

    comparisons = [("r2", "r0"), ("r1", "r0"), ("router", "r0"), ("r2", "r1"), ("router", "r2")]
    rows = []
    for a, b in comparisons:
        ps, n = paired(a, b)
        row = {"comparison": f"{a} vs {b}", "n": n}
        row.update(ps)
        rows.append(row)
        print(row)

    # FDR 校正（所有 p 值扁平化）
    all_ps = [(r["comparison"], m, r[m]) for r in rows for m in METRICS if r[m] is not None]
    vals = [p for _, _, p in all_ps]
    qs = stats.bh_fdr(vals) if hasattr(stats, "bh_fdr") else None
    if qs is None:
        from statsmodels.stats.multitest import multipletests
        qs = multipletests(vals, method="fdr_bh")[1]
    qmap = {k: q for k, q in zip([(c, m) for c, m, _ in all_ps], qs)}
    for r in rows:
        for m in METRICS:
            if r[m] is not None:
                r[f"q_{m}"] = round(qmap[(r["comparison"], m)], 6)
            else:
                r[f"q_{m}"] = None

    df = __import__("pandas").DataFrame(rows)
    stats.save_table(df, "gen_significance.csv")
    print("\n显著性表已保存: outputs/tables/gen_significance.csv")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
