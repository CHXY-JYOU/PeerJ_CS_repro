# -*- coding: utf-8 -*-
"""数据加载与五属性计算：指代密度 / 省略程度 / 歧义度 / 话题跳转 / 轮次位置。全自动，零人工标注。"""
import json
import math
import numpy as np
import jieba

from . import config


# ============ 数据加载 ============
def load_dataset(path=config.DATASET_PATH):
    """返回对话列表。统一结构：{id, rounds: [{question, answer, ...}]}
    LexRAG dataset.json：1,013 段对话 × 5 轮，每轮 {user, assistant, keyword[], article[]}。
    在此做字段归一化（conversation/user → rounds/question），下游模块统一消费。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # 兼容两种可能结构：list 或 {conversations: [...]}
    if isinstance(data, dict) and "conversations" in data:
        data = data["conversations"]
    for conv in data:
        if "conversation" in conv and "rounds" not in conv:
            rounds = []
            for turn in conv["conversation"]:
                rounds.append({
                    "question": turn.get("user", ""),
                    "answer": turn.get("assistant", ""),
                    "keyword": turn.get("keyword", []),
                    "article": turn.get("article", []),
                })
            conv["rounds"] = rounds
    return data


def load_law_library(path=config.LAW_LIBRARY_PATH):
    """返回法条列表 [{id, title, content, category?}]。用于歧义度主题分布。"""
    laws = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            laws.append(json.loads(line))
    return laws


# ============ 分词辅助 ============
def tokenize(text):
    """jieba 分词，返回词元列表。"""
    return [w for w in jieba.lcut(text) if w.strip()]


# ============ 属性 1：指代密度 ============
def coref_density(text):
    toks = tokenize(text)
    if not toks:
        return 0.0
    n_coref = sum(1 for t in toks if t in config.COREF_PRONOUNS)
    return n_coref / len(toks)


# ============ 属性 2：省略程度 ============
def ellipsis_degree(q_prev, q_cur):
    """1 − |tok(q_t) ∩ tok(q_{t-1})| / |tok(q_t)|，值越高省略越重。"""
    cur = set(tokenize(q_cur))
    prev = set(tokenize(q_prev)) if q_prev else set()
    if not cur:
        return 1.0
    return 1.0 - len(cur & prev) / len(cur)


# ============ 属性 3：歧义度（检索主题分布熵）============
def retrieval_topics(query, retriever, law_categories, k=10):
    """检索 top-k 法条，返回其主题（类别）列表。retriever.search 返回法条 id 列表。"""
    ids = retriever.search(query, k=k)
    cats = [law_categories.get(i, "unknown") for i in ids]
    return cats


def topic_entropy(topics, n_categories=27):
    """H = −Σ p·log p（以 e 为底）。"""
    if not topics:
        return 0.0
    counts = {}
    for t in topics:
        counts[t] = counts.get(t, 0) + 1
    total = len(topics)
    h = 0.0
    for c in counts.values():
        p = c / total
        h -= p * math.log(p)
    return h


# ============ 属性 4：话题跳转 ============
def topic_shift(emb_prev, emb_cur):
    """1 − cos(e_t, e_{t-1})，越大跳转越强。emb 为 numpy 向量。"""
    if emb_prev is None or emb_cur is None:
        return 0.0
    a = emb_prev / (np.linalg.norm(emb_prev) + 1e-9)
    b = emb_cur / (np.linalg.norm(emb_cur) + 1e-9)
    return 1.0 - float(np.dot(a, b))


# ============ 批量属性计算 ============
def compute_attributes(convs, embed_fn, retriever, law_categories):
    """对全部对话计算五属性。返回 list of dict（每条查询一条）。"""
    rows = []
    for conv in convs:
        rounds = conv.get("rounds", conv.get("turns", []))
        prev_q = None
        prev_emb = None
        for t, rnd in enumerate(rounds, start=1):
            q = rnd.get("question", "").strip()
            if not q:
                prev_q, prev_emb = q, None
                continue
            row = {
                "conv_id": conv.get("id", conv.get("conv_id", "")),
                "turn": t,
                "question": q,
            }
            row["coref"] = coref_density(q)
            row["ellip"] = ellipsis_degree(prev_q, q)
            # 歧义度：检索 top-10 的主题熵
            try:
                topics = retrieval_topics(q, retriever, law_categories, k=config.TOP_K)
                row["ambig"] = topic_entropy(topics)
            except Exception:
                row["ambig"] = 0.0
            # 话题跳转：相邻轮嵌入余弦补值
            cur_emb = embed_fn(q)
            row["shift"] = topic_shift(prev_emb, cur_emb)
            prev_emb = cur_emb
            prev_q = q
            rows.append(row)
    return rows


def build_law_categories(laws):
    """法条 id -> 主题类别。优先 category/law_type 字段；
    否则从 name（《XXX》第N条）提取法规名作主题——同一部法律的法条归一类。"""
    import re
    cat = {}
    for law in laws:
        lid = law.get("id", law.get("law_id", ""))
        c = law.get("category") or law.get("law_type")
        if not c:
            name = law.get("name") or law.get("title") or ""
            m = re.search(r"《(.+?)》", name)
            c = m.group(1) if m else (name[:6] if name else "unknown")
        cat[lid] = c
    return cat
