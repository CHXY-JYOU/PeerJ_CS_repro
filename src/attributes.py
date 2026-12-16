# -*- coding: utf-8 -*-
"""Data loading and computation of the five attribution features:
coreference density, ellipsis degree, ambiguity, topic shift and turn
position. Fully automatic, with no manual annotation.
"""
import json
import math
import numpy as np
import jieba

from . import config


# ============ Data loading ============
def load_dataset(path=config.DATASET_PATH):
    """Return the list of dialogues, normalised to {id, rounds: [{question, answer, ...}]}.

    LexRAG dataset.json holds 1,013 dialogues x 5 turns; each turn is
    {user, assistant, keyword[], article[]}. Field names are normalised here
    (conversation/user -> rounds/question) so that downstream modules can
    consume a single schema.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Support both possible structures: a list, or {"conversations": [...]}.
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
    """Return the provision list [{id, title, content, category?}].

    Used to derive the topic distribution for the ambiguity feature.
    """
    laws = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            laws.append(json.loads(line))
    return laws


# ============ Tokenisation helper ============
def tokenize(text):
    """Segment Chinese text with jieba and return the token list."""
    return [w for w in jieba.lcut(text) if w.strip()]


# ============ Feature 1: coreference density ============
def coref_density(text):
    toks = tokenize(text)
    if not toks:
        return 0.0
    n_coref = sum(1 for t in toks if t in config.COREF_PRONOUNS)
    return n_coref / len(toks)


# ============ Feature 2: ellipsis degree ============
def ellipsis_degree(q_prev, q_cur):
    """1 - |tok(q_t) & tok(q_{t-1})| / |tok(q_t)|; higher means more ellipsis."""
    cur = set(tokenize(q_cur))
    prev = set(tokenize(q_prev)) if q_prev else set()
    if not cur:
        return 1.0
    return 1.0 - len(cur & prev) / len(cur)


# ============ Feature 3: ambiguity (entropy of retrieved topics) ============
def retrieval_topics(query, retriever, law_categories, k=10):
    """Retrieve the top-k provisions and return their topic (category) list.

    retriever.search returns a list of provision ids.
    """
    ids = retriever.search(query, k=k)
    cats = [law_categories.get(i, "unknown") for i in ids]
    return cats


def topic_entropy(topics, n_categories=27):
    """H = -sum p * log p (natural logarithm)."""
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


# ============ Feature 4: topic shift ============
def topic_shift(emb_prev, emb_cur):
    """1 - cos(e_t, e_{t-1}); larger values indicate a stronger topic shift.

    Embeddings are numpy vectors.
    """
    if emb_prev is None or emb_cur is None:
        return 0.0
    a = emb_prev / (np.linalg.norm(emb_prev) + 1e-9)
    b = emb_cur / (np.linalg.norm(emb_cur) + 1e-9)
    return 1.0 - float(np.dot(a, b))


# ============ Batch computation ============
def compute_attributes(convs, embed_fn, retriever, law_categories):
    """Compute the five features for every dialogue turn.

    Returns a list of dicts, one row per query.
    """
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
            # Ambiguity: topic entropy over the top-10 retrieved provisions.
            try:
                topics = retrieval_topics(q, retriever, law_categories, k=config.TOP_K)
                row["ambig"] = topic_entropy(topics)
            except Exception:
                row["ambig"] = 0.0
            # Topic shift: 1 - cosine similarity between adjacent turn embeddings.
            cur_emb = embed_fn(q)
            row["shift"] = topic_shift(prev_emb, cur_emb)
            prev_emb = cur_emb
            prev_q = q
            rows.append(row)
    return rows


def build_law_categories(laws):
    """Map provision id -> topic category.

    The category/law_type field is used when present; otherwise the statute
    name is extracted from the provision name (for example the title between
    the angle quotation marks in "<Statute name> Article N"), so that
    provisions of the same statute share one topic.
    """
    import re
    cat = {}
    for law in laws:
        lid = law.get("id", law.get("law_id", ""))
        c = law.get("category") or law.get("law_type")
        if not c:
            name = law.get("name") or law.get("title") or ""
            m = re.search(config.TITLE_OPEN + r"(.+?)" + config.TITLE_CLOSE, name)
            c = m.group(1) if m else (name[:6] if name else "unknown")
        cat[lid] = c
    return cat