# -*- coding: utf-8 -*-
"""Rewriting strategies R0 / R1 / R2.

R0 uses the original query unchanged, R1 applies generic conversational
rewriting, and R2 applies legal-domain rewriting.

Language note: the prompt templates and the history formatting strings below
are Chinese by design. The benchmark queries and the legal corpus are Chinese,
and the rewrites must stay in the language of the data; translating the
templates would change the task. English glosses are given in the comments
above each template so that reviewers can follow them.
"""
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

from . import config

# Reuse cached rewrites to avoid repeated billable API calls.
_CACHE_FILE = os.environ.get(
    "REWRITE_CACHE", os.path.join(config.RESULTS_DIR, "rewrites.jsonl")
)
# Pre-computed rewrites shipped with the package (read-only fallback, so that
# all tables can be reproduced without API access).
_FALLBACK_CACHE = os.path.join(config.PROJECT_ROOT, "data", "processed", "rewrites.jsonl")


# ============ Prompts ============
# The templates live in prompts/*.txt as plain text, in Chinese, because the
# benchmark queries and the provision library are Chinese and translating the
# instructions would change the task. English glosses of every template are in
# prompts/README.md; the source code itself is English-only.
#
# R1 (generic): "Task: you rewrite conversational queries. Given the dialogue
# history and the current question, produce a standalone query that a search
# engine can use. Requirements: (1) resolve pronouns and elided content so the
# query is understandable out of context; (2) keep all key information of the
# original question (time, amount, parties, action); (3) output only the
# rewritten query, with no explanation."
R1_PROMPT = config.read_template("R1_generic_rewriting.txt")

# R2 (legal-domain): same task, with two additional requirements - normalise
# colloquial statute names to their official full titles (for example
# "labour law" -> "Labour Law of the People's Republic of China"), and map
# everyday wording onto legal terminology (for example "I was fired" ->
# "the employer unilaterally terminates the labour contract"), while
# preserving all legally relevant elements verbatim.
R2_PROMPT = config.read_template("R2_legal_domain_rewriting.txt")

# System message given to the rewriter, and the speaker labels used when the
# dialogue history is serialised. Both are Chinese by design and are loaded
# from prompts/ so that the code stays free of Chinese literals.
_SYSTEM_MESSAGE = config.read_template("rewrite_system_message.txt")
with open(os.path.join(config.PROMPTS_DIR, "history_labels.json"), encoding="utf-8") as _f:
    _LABELS = json.load(_f)


# ============ History formatting ============
def build_history(rounds, cur_t):
    """Concatenate the dialogue history before turn cur_t (1-indexed).

    Speaker labels are Chinese ("user:" / "assistant:") because the prompt and
    the data are Chinese; they are read from prompts/history_labels.json.
    """
    lines = []
    for idx, rnd in enumerate(rounds[: cur_t - 1], start=1):
        q = rnd.get("question", "")
        a = rnd.get("answer", "")
        lines.append(_LABELS["user"] + q)
        if a:
            lines.append(_LABELS["assistant"] + a)
    return "\n".join(lines)


# ============ Rewriting call ============
def call_rewrite(question, history, strategy):
    if strategy == "r0":
        return question
    client = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL, timeout=60)
    prompt = R2_PROMPT if strategy == "r2" else R1_PROMPT
    resp = client.chat.completions.create(
        model=config.REWRITE_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_MESSAGE},
            {"role": "user", "content": prompt.format(history=history, question=question)},
        ],
        temperature=0,
        max_tokens=128,
    )
    return resp.choices[0].message.content.strip()


# ============ Cache I/O ============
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


# ============ Batch rewriting ============
_lock = threading.Lock()


def _rewrite_one(args):
    cid, t, s, q, history = args
    try:
        rewritten = call_rewrite(q, history, s)
        return (cid, t, s, rewritten, None)
    except Exception as e:
        return (cid, t, s, None, e)  # Failures are not cached, so a rerun retries them.


def rewrite_all(convs, strategies=("r1", "r2")):
    """Rewrite every query under each strategy.

    Returns dict[(conv_id, turn, strategy)] -> rewritten text. R0 performs no
    rewriting, so the original query is used directly at the call site and is
    not generated here. API calls run concurrently (8 threads by default).
    Failed items are not written to the cache, so a rerun fills them in.
    """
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
        print("[rewrite] Nothing to rewrite (everything is cached)")
        return cache
    print(f"[rewrite] {len(pending)} items to rewrite, concurrency {config.REWRITE_CONCURRENCY} ...")
    done = 0
    with ThreadPoolExecutor(max_workers=config.REWRITE_CONCURRENCY) as ex:
        futures = [ex.submit(_rewrite_one, p) for p in pending]
        for fut in as_completed(futures):
            cid, t, s, rewritten, err = fut.result()
            if err:
                print(f"[rewrite] Failed conv={cid} turn={t} {s}: {err}")
            else:
                with _lock:
                    cache[(cid, t, s)] = rewritten
            done += 1
            if done % 20 == 0:
                save_cache(cache)  # Incremental save: at most 20 items lost on a crash.
                print(f"[rewrite] Progress {done}/{len(pending)} (cached: {len(cache)})")
    save_cache(cache)
    print(f"[rewrite] Done, {len(cache)} cached items (failed items skipped; a rerun fills them in)")
    return cache