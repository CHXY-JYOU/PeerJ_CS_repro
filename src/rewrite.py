# -*- coding: utf-8 -*-
"""改写策略 R0/R1/R2。R0 直用原查询；R1 通用改写；R2 法律领域化改写。"""
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

from . import config

# 复用缓存的改写结果，避免重复调用 API 产生费用
_CACHE_FILE = os.environ.get(
    "REWRITE_CACHE", os.path.join(config.RESULTS_DIR, "rewrites.jsonl")
)
# 仓库自带的已运行结果（只读回退；没有 API 时可复现表格）
_FALLBACK_CACHE = os.path.join(config.PROJECT_ROOT, "data", "processed", "rewrites.jsonl")


# ============ 提示词 ============
R1_PROMPT = """【任务】你是对话查询改写助手。根据对话历史，将用户当前的问题改写为一条独立、完整、可被搜索引擎检索的查询。

【对话历史】
{history}

【当前问题】
{question}

【要求】
1. 补全代词与省略成分，使查询脱离上下文也可理解；
2. 保留原问题的全部关键信息（时间、金额、主体、行为）；
3. 只输出改写后的查询，不要输出任何解释。"""

R2_PROMPT = """【任务】你是法律咨询查询改写助手。根据对话历史，将用户当前的问题改写为一条独立、完整、可被法律条文检索系统使用的查询。

【对话历史】
{history}

【当前问题】
{question}

【要求】
1. 补全代词与省略成分，使查询脱离上下文也可理解；
2. 【法条名规范化】口语化的法律名称改写为规范全称，例如"劳动法"→《中华人民共和国劳动法》；
3. 【法律术语补全】生活化表述补全为法律术语，例如"被开除了"→"用人单位单方解除劳动合同"；
4. 【关键要素保留】时间、金额、主体、行为等法律要件必须原样保留；
5. 只输出改写后的查询，不要输出任何解释。"""


# ============ 历史拼接 ============
def build_history(rounds, cur_t):
    """拼接第 cur_t 轮之前的对话历史（1-indexed）。"""
    lines = []
    for idx, rnd in enumerate(rounds[: cur_t - 1], start=1):
        q = rnd.get("question", "")
        a = rnd.get("answer", "")
        lines.append(f"用户：{q}")
        if a:
            lines.append(f"助手：{a}")
    return "\n".join(lines)


# ============ 改写调用 ============
def call_rewrite(question, history, strategy):
    if strategy == "r0":
        return question
    client = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL, timeout=60)
    prompt = R2_PROMPT if strategy == "r2" else R1_PROMPT
    resp = client.chat.completions.create(
        model=config.REWRITE_MODEL,
        messages=[
            {"role": "system", "content": "你是一名专业的中文查询改写助手。"},
            {"role": "user", "content": prompt.format(history=history, question=question)},
        ],
        temperature=0,
        max_tokens=128,
    )
    return resp.choices[0].message.content.strip()


# ============ 缓存读写 ============
def load_cache():
    cache = {}
    paths = [_CACHE_FILE, _FALLBACK_CACHE]
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cache[(rec["conv_id"], rec["turn"], rec["strategy"])] = rec["rewritten"]
        break
    return cache


def save_cache(cache):
    with open(_CACHE_FILE, "w", encoding="utf-8") as f:
        for (cid, turn, strategy), text in cache.items():
            f.write(json.dumps({"conv_id": cid, "turn": turn, "strategy": strategy, "rewritten": text}, ensure_ascii=False) + "\n")


# ============ 批量改写 ============
_lock = threading.Lock()


def _rewrite_one(args):
    cid, t, s, q, history = args
    try:
        rewritten = call_rewrite(q, history, s)
        return (cid, t, s, rewritten, None)
    except Exception as e:
        return (cid, t, s, None, e)  # 失败不入缓存：重跑时会自动重试


def rewrite_all(convs, strategies=("r1", "r2")):
    """对全部查询生成各策略改写。返回 dict[(conv_id, turn, strategy)] -> rewritten。
    R0 不改写，调用处直接使用原查询，不在此生成。并发调用 API 以缩短耗时（默认 8 线程）。
    失败项不写入缓存（写 None），重跑时自动补齐。"""
    cache = load_cache()
    pending = []
    for conv in convs:
        rounds = conv.get("rounds", conv.get("turns", []))
        cid = conv.get("id", conv.get("conv_id", ""))
        for t, rnd in enumerate(rounds, start=1):
            q = rnd.get("question", "").strip()
            if not q:
                continue
            history = build_history(rounds, t)
            for s in strategies:
                if (cid, t, s) not in cache:
                    pending.append((cid, t, s, q, history))
    if not pending:
        print("[rewrite] 无待改写项（全部已缓存）")
        return cache
    print(f"[rewrite] 待改写 {len(pending)} 项，并发 {config.REWRITE_CONCURRENCY} ...")
    done = 0
    with ThreadPoolExecutor(max_workers=config.REWRITE_CONCURRENCY) as ex:
        futures = [ex.submit(_rewrite_one, p) for p in pending]
        for fut in as_completed(futures):
            cid, t, s, rewritten, err = fut.result()
            if err:
                print(f"[rewrite] 失败 conv={cid} turn={t} {s}: {err}")
            else:
                with _lock:
                    cache[(cid, t, s)] = rewritten
            done += 1
            if done % 20 == 0:
                save_cache(cache)  # 增量保存：崩溃最多丢 20 条
                print(f"[rewrite] 进度 {done}/{len(pending)}（缓存 {len(cache)} 条）")
    save_cache(cache)
    print(f"[rewrite] 完成，共 {len(cache)} 条缓存（失败项已跳过，重跑可补齐）")
    return cache
