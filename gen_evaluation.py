# -*- coding: utf-8 -*-
"""生成端评估（LexRAG 任务二）：R0/R1/R2 三策略 + 三系统生成对比。

用法：
    D:\\anaconda202608\\python.exe -u gen_evaluation.py --mode full --retriever dense

流程：加载数据 → 属性 → R0/R1/R2 检索 → 对话级划分 + LR 路由训练 →
      对测试集 4 组（r0/r1/r2/router）用生成器（qwen-plus）生成回答 →
      评估 ROUGE-L / BLEU / BERTScore(可选) / 关键词准确率（对照专家标注 answer/keyword）→ 表格。

缓存：results/generations.jsonl（每 20 条增量保存，失败项不入缓存，重跑自动补齐）。
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# BERTScore 中文模型从 HF 下载：国内走镜像（必须在 import bert_score 前设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from src import config, attributes, rewrite, retrieve, evaluate, routing, stats

GEN_PROMPT = (
    "你是一位专业、严谨的中国法律咨询助手。请根据【用户问题】和【检索到的相关法条】"
    "给出准确、专业、完整、通俗的回答。只能依据给定法条回答，不得编造法条或遗漏关键法条信息。\n"
    "【用户问题】\n{question}\n"
    "【检索到的相关法条】\n{articles}\n"
    "【回答】"
)

GEN_CACHE_PATH = os.environ.get(
    "GEN_CACHE_PATH", os.path.join(config.RESULTS_DIR, "generations.jsonl")
)
SAVE_EVERY = 20


def _load_cache():
    cache = {}
    if os.path.exists(GEN_CACHE_PATH):
        with open(GEN_CACHE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                cache[(d["conv_id"], d["turn"], d["strategy"])] = d["response"]
    return cache


def _save_append(cache, items):
    with open(GEN_CACHE_PATH, "a", encoding="utf-8") as f:
        for d in items:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def gen_one(client, model, question, article_ids, laws_by_id, retriever):
    lines = []
    for i, aid in enumerate(article_ids[:config.TOP_K]):
        law = laws_by_id.get(aid, {})
        name = retriever.id_to_name(aid)
        content = str(law.get("content", ""))
        lines.append(f"{i + 1}. {name}：{content}")
    prompt = GEN_PROMPT.format(question=question, articles="\n".join(lines))
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=512,
    )
    return resp.choices[0].message.content.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    parser.add_argument("--retriever", choices=["dense", "bm25"], default="dense")
    parser.add_argument("--gen-concurrency", type=int, default=16)
    parser.add_argument("--max-gen", type=int, default=0, help="仅生成前 N 条（调试）")
    parser.add_argument("--skip-gen", action="store_true", help="跳过生成，仅重算评估")
    args = parser.parse_args()

    n = config.PILOT_DIALOGS if args.mode == "pilot" else config.FULL_DIALOGS
    print(f"=== 生成端评估 | mode={args.mode} | retriever={args.retriever} | gen_conc={args.gen_concurrency} ===")

    convs = attributes.load_dataset()[:n]
    laws = attributes.load_law_library()
    print(f"对话: {len(convs)} 段 | 法条: {len(laws)} 条")
    laws_by_id = {law.get("id"): law for law in laws}

    retriever = retrieve.load_retriever(args.retriever, laws=laws)
    law_cats = attributes.build_law_categories(laws)
    if hasattr(retriever, "embed"):
        attr_retriever = retriever
    else:
        attr_retriever = retrieve.load_retriever("dense", laws=laws)
    embed_one = lambda t: attr_retriever.embed([t])[0]

    print("计算查询属性 ...")
    rows = attributes.compute_attributes(convs, embed_one, retriever, law_cats)

    print("加载改写结果 ...")
    cache = rewrite.load_cache()
    for s in ("r1", "r2"):
        print(f"  策略 {s}: {sum(1 for k in cache if k[2] == s)} 条")

    print("R0/R1/R2 检索 ...")
    # (cid, turn) → (answer, keyword)：从对话原数据直接取专家标注
    ref_map = {}
    for conv in convs:
        cid = conv.get("id", conv.get("conv_id", ""))
        for t, rnd in enumerate(conv.get("rounds", []), start=1):
            ref_map[(cid, t)] = (rnd.get("answer", ""), rnd.get("keyword", []))
    query_records = []
    for row in rows:
        cid, turn, q = row["conv_id"], row["turn"], row["question"]
        r1 = cache.get((cid, turn, "r1"), q)
        r2 = cache.get((cid, turn, "r2"), q)
        answer, keyword = ref_map.get((cid, turn), ("", []))
        query_records.append({
            "conv_id": cid, "turn": turn, "question": q,
            "answer": answer,
            "keyword": keyword,
            "attrs": {k: row.get(k, 0.0) for k in routing.FEATURE_NAMES},
            "retrieved_r0": retriever.search(q, k=config.TOP_K),
            "retrieved_r1": retriever.search(r1, k=config.TOP_K),
            "retrieved_r2": retriever.search(r2, k=config.TOP_K),
        })
    print(f"检索完成: {len(query_records)} 条")

    # 划分 + LR 训练（与主实验完全一致）
    relevant = evaluate.build_relevant_map(convs)
    y = np.asarray([
        1.0 if evaluate.recall_at_k(rec["retrieved_r2"], relevant.get((rec["conv_id"], rec["turn"]), []))
              - evaluate.recall_at_k(rec["retrieved_r0"], relevant.get((rec["conv_id"], rec["turn"]), [])) > 0
        else 0.0
        for rec in query_records], dtype="float32")
    meta = [{"conv_id": rec["conv_id"], "turn": rec["turn"]} for rec in query_records]
    X = np.asarray([[rec["attrs"][f] for f in routing.FEATURE_NAMES] for rec in query_records], dtype="float32")
    train_idx, test_idx = routing.dialogue_split(meta, seed=config.SEED)
    print(f"对话级划分: 训练 {len(train_idx)} / 测试 {len(test_idx)}")

    router = routing.make_router("lr")
    router.fit(X[train_idx], y[train_idx])
    pred = router.predict(X[test_idx])

    # 测试集 4 组检索输入（r0/r1/r2/router）
    strategies = {"r0": "retrieved_r0", "r1": "retrieved_r1", "r2": "retrieved_r2"}
    gen_items = []  # (key, strategy, question, retrieved)
    for i, idx in enumerate(test_idx):
        rec = query_records[idx]
        for strat, field in strategies.items():
            gen_items.append((rec["conv_id"], rec["turn"], strat, rec["question"], rec[field]))
        # router 组
        field = strategies["r2"] if pred[i] == 1 else strategies["r0"]
        gen_items.append((rec["conv_id"], rec["turn"], "router", rec["question"], rec[field]))
    print(f"待生成: {len(gen_items)} 条（测试集 {len(test_idx)} × 4 组）")

    # 生成（增量缓存）
    if args.max_gen > 0:
        gen_items = gen_items[:args.max_gen]
    gen_cache = _load_cache()
    print(f"已有生成缓存: {len(gen_cache)} 条")

    if not args.skip_gen:
        from openai import OpenAI
        client = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL)
        todo = [(cid, turn, strat, q, ret) for (cid, turn, strat, q, ret) in gen_items
                if (cid, turn, strat) not in gen_cache]
        print(f"待生成（缓存缺失）: {len(todo)} 条")

        def work(item):
            cid, turn, strat, q, ret = item
            t0 = time.time()
            try:
                resp = gen_one(client, config.GEN_MODEL, q, ret, laws_by_id, retriever)
                return {"conv_id": cid, "turn": turn, "strategy": strat, "response": resp, "t": round(time.time() - t0, 2)}
            except Exception as e:
                print(f"[gen] 失败 ({cid},{turn},{strat}): {str(e)[:100]}")
                return None

        done, pending_buf = 0, []
        with ThreadPoolExecutor(max_workers=args.gen_concurrency) as ex:
            for i, res in enumerate(ex.map(work, todo)):
                if res is None:
                    continue
                key = (res["conv_id"], res["turn"], res["strategy"])
                gen_cache[key] = res["response"]
                pending_buf.append(res)
                done += 1
                if len(pending_buf) >= SAVE_EVERY:
                    _save_append(gen_cache, pending_buf)
                    pending_buf = []
                if i % 100 == 0:
                    print(f"[gen] 进度 {i}/{len(todo)}（本次新增 {done}）")
        if pending_buf:
            _save_append(gen_cache, pending_buf)
        print(f"生成完成: 本次新增 {done} 条，缓存总 {len(gen_cache)} 条")

    # 评估（对照专家标注 answer / keyword）
    print("计算生成指标（ROUGE-L / BLEU / 关键词准确率 / BERTScore(可选)）...")
    from src.evaluate import rouge_l, bleu, keyword_accuracy

    # 收集全部评估样本（去重，按 (cid, turn, strat)）
    seen = set()
    samples = []
    for cid, turn, strat, q, ret in gen_items:
        if (cid, turn, strat) in seen:
            continue
        seen.add((cid, turn, strat))
        resp = gen_cache.get((cid, turn, strat), "")
        if not resp:
            continue
        idx = next(i for i, r in enumerate(query_records) if r["conv_id"] == cid and r["turn"] == turn)
        rec = query_records[idx]
        samples.append((strat, resp, rec["answer"], rec["keyword"]))
    print(f"评估样本: {len(samples)} 条")

    # 组级汇总：strategy × metric
    group_metrics = {s: {"rouge_l": [], "bleu": [], "kw_acc": [], "bertscore": []} for s in
                     ("r0", "r1", "r2", "router")}
    for strat, resp, ref, kw in samples:
        group_metrics[strat]["rouge_l"].append(rouge_l(resp, ref))
        group_metrics[strat]["bleu"].append(bleu(resp, ref))
        group_metrics[strat]["kw_acc"].append(keyword_accuracy(resp, kw))

    # BERTScore：批量分块（模型只加载一次）
    use_bs = True
    try:
        from bert_score import score as bscore
    except Exception as e:
        print(f"[warn] BERTScore 不可用: {e}")
        use_bs = False
    if use_bs:
        all_resp = [s[1] for s in samples]
        all_ref = [s[2] for s in samples]
        bs_vals = []
        CHUNK = 32
        for i in range(0, len(all_resp), CHUNK):
            cr, cf = all_resp[i:i + CHUNK], all_ref[i:i + CHUNK]
            try:
                _, _, F1 = bscore(cr, cf, lang="zh", verbose=False)
                bs_vals.extend([float(x) for x in F1])
            except Exception as e:
                print(f"[warn] BERTScore 分块 {i} 失败: {e}")
                bs_vals.extend([None] * len(cr))
        for (strat, _, _, _), f1 in zip(samples, bs_vals):
            if f1 is not None:
                group_metrics[strat]["bertscore"].append(f1)
        n_bs = sum(1 for v in bs_vals if v is not None)
        print(f"BERTScore 有效样本: {n_bs}")
    else:
        n_bs = 0

    rows_out = []
    for strat in ("r0", "r1", "r2", "router"):
        m = group_metrics[strat]
        row = {"strategy": strat, "n": len(m["rouge_l"])}
        for metric in ("rouge_l", "bleu", "kw_acc"):
            row[metric] = round(float(np.mean(m[metric])), 4) if m[metric] else None
        if use_bs and m["bertscore"]:
            row["bertscore"] = round(float(np.mean(m["bertscore"])), 4)
        else:
            row["bertscore"] = None
        rows_out.append(row)
        print(row)

    df = __import__("pandas").DataFrame(rows_out)
    stats.save_table(df, "gen_summary.csv")
    print(f"\n生成端评估完成。表格: results/tables/gen_summary.csv（BERTScore 有效样本 {n_bs}）")


if __name__ == "__main__":
    main()
