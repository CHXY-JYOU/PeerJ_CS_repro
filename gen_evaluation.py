# -*- coding: utf-8 -*-
"""Generation-side evaluation (LexRAG task 2): the R0/R1/R2 strategies and the
three-system generation comparison.

Usage:
    python gen_evaluation.py --mode full --retriever dense

Pipeline: load data -> features -> R0/R1/R2 retrieval -> dialogue-level split
and LR router training -> generate answers for the four test-set groups
(r0/r1/r2/router) with the generator (qwen-plus) -> score ROUGE-L, BLEU,
BERTScore (optional) and keyword accuracy against the expert reference answer
and keywords -> table.

Cache: outputs/generations.jsonl (flushed every 20 items; failed items are not
cached and are retried on the next run).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# The Chinese BERTScore model is downloaded from the HF hub; a mirror is used
# by default (it must be set before bert_score is imported).
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from src import config, attributes, rewrite, retrieve, evaluate, routing, stats

# Generation prompt (Chinese by design: the questions, the provisions and the
# reference answers are all Chinese). English gloss: "You are a professional,
# rigorous Chinese legal-consultation assistant. Using only the retrieved
# provisions, give an accurate, professional, complete and plain-language
# answer. Answer only from the provisions given; do not invent provisions or
# omit key information."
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
    parser.add_argument("--max-gen", type=int, default=0, help="generate only the first N items (debugging)")
    parser.add_argument("--skip-gen", action="store_true", help="skip generation, only recompute the scores")
    args = parser.parse_args()

    n = config.PILOT_DIALOGS if args.mode == "pilot" else config.FULL_DIALOGS
    print(f"=== Generation-side evaluation | mode={args.mode} | retriever={args.retriever} | gen_conc={args.gen_concurrency} ===")

    convs = attributes.load_dataset()[:n]
    laws = attributes.load_law_library()
    print(f"Dialogues: {len(convs)} | provisions: {len(laws)}")
    laws_by_id = {law.get("id"): law for law in laws}

    retriever = retrieve.load_retriever(args.retriever, laws=laws)
    law_cats = attributes.build_law_categories(laws)
    if hasattr(retriever, "embed"):
        attr_retriever = retriever
    else:
        attr_retriever = retrieve.load_retriever("dense", laws=laws)
    embed_one = lambda t: attr_retriever.embed([t])[0]

    print("Computing query features ...")
    rows = attributes.compute_attributes(convs, embed_one, retriever, law_cats)

    print("Loading rewrites ...")
    cache = rewrite.load_cache()
    for s in ("r1", "r2"):
        print(f"  strategy {s}: {sum(1 for k in cache if k[2] == s)} entries")

    print("R0/R1/R2 retrieval ...")
    # (cid, turn) -> (answer, keyword): expert annotations taken directly from the source data.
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
    print(f"Retrieval done: {len(query_records)} queries")

    # Split and LR training, identical to the main experiment.
    relevant = evaluate.build_relevant_map(convs)
    y = np.asarray([
        1.0 if evaluate.recall_at_k(rec["retrieved_r2"], relevant.get((rec["conv_id"], rec["turn"]), []))
              - evaluate.recall_at_k(rec["retrieved_r0"], relevant.get((rec["conv_id"], rec["turn"]), [])) > 0
        else 0.0
        for rec in query_records], dtype="float32")
    meta = [{"conv_id": rec["conv_id"], "turn": rec["turn"]} for rec in query_records]
    X = np.asarray([[rec["attrs"][f] for f in routing.FEATURE_NAMES] for rec in query_records], dtype="float32")
    train_idx, test_idx = routing.dialogue_split(meta, seed=config.SEED)
    print(f"Dialogue-level split: train {len(train_idx)} / test {len(test_idx)}")

    router = routing.make_router("lr")
    router.fit(X[train_idx], y[train_idx])
    pred = router.predict(X[test_idx])

    # Four test-set retrieval inputs (r0/r1/r2/router).
    strategies = {"r0": "retrieved_r0", "r1": "retrieved_r1", "r2": "retrieved_r2"}
    gen_items = []  # (key, strategy, question, retrieved)
    for i, idx in enumerate(test_idx):
        rec = query_records[idx]
        for strat, field in strategies.items():
            gen_items.append((rec["conv_id"], rec["turn"], strat, rec["question"], rec[field]))
        # router group
        field = strategies["r2"] if pred[i] == 1 else strategies["r0"]
        gen_items.append((rec["conv_id"], rec["turn"], "router", rec["question"], rec[field]))
    print(f"To generate: {len(gen_items)} items (test set {len(test_idx)} x 4 groups)")

    # Generation with an incremental cache.
    if args.max_gen > 0:
        gen_items = gen_items[:args.max_gen]
    gen_cache = _load_cache()
    print(f"Existing generation cache: {len(gen_cache)} items")

    if not args.skip_gen:
        from openai import OpenAI
        client = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL)
        todo = [(cid, turn, strat, q, ret) for (cid, turn, strat, q, ret) in gen_items
                if (cid, turn, strat) not in gen_cache]
        print(f"Missing from cache, to generate: {len(todo)} items")

        def work(item):
            cid, turn, strat, q, ret = item
            t0 = time.time()
            try:
                resp = gen_one(client, config.GEN_MODEL, q, ret, laws_by_id, retriever)
                return {"conv_id": cid, "turn": turn, "strategy": strat, "response": resp, "t": round(time.time() - t0, 2)}
            except Exception as e:
                print(f"[gen] Failed ({cid},{turn},{strat}): {str(e)[:100]}")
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
                    print(f"[gen] Progress {i}/{len(todo)} (added this run: {done})")
        if pending_buf:
            _save_append(gen_cache, pending_buf)
        print(f"Generation done: {done} added this run, {len(gen_cache)} cached in total")

    # Scoring against the expert reference answer and keywords.
    print("Computing generation metrics (ROUGE-L / BLEU / keyword accuracy / BERTScore optional) ...")
    from src.evaluate import rouge_l, bleu, keyword_accuracy

    # Collect all evaluation samples, deduplicated by (cid, turn, strat).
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
    print(f"Evaluation samples: {len(samples)}")

    # Group-level aggregation: strategy x metric.
    group_metrics = {s: {"rouge_l": [], "bleu": [], "kw_acc": [], "bertscore": []} for s in
                     ("r0", "r1", "r2", "router")}
    for strat, resp, ref, kw in samples:
        group_metrics[strat]["rouge_l"].append(rouge_l(resp, ref))
        group_metrics[strat]["bleu"].append(bleu(resp, ref))
        group_metrics[strat]["kw_acc"].append(keyword_accuracy(resp, kw))

    # BERTScore in chunks, so that the model is loaded only once.
    use_bs = True
    try:
        from bert_score import score as bscore
    except Exception as e:
        print(f"[warn] BERTScore unavailable: {e}")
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
                print(f"[warn] BERTScore chunk {i} failed: {e}")
                bs_vals.extend([None] * len(cr))
        for (strat, _, _, _), f1 in zip(samples, bs_vals):
            if f1 is not None:
                group_metrics[strat]["bertscore"].append(f1)
        n_bs = sum(1 for v in bs_vals if v is not None)
        print(f"BERTScore valid samples: {n_bs}")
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
    print(f"\nGeneration-side evaluation done. Table: outputs/tables/gen_summary.csv (BERTScore valid samples: {n_bs})")


if __name__ == "__main__":
    main()
