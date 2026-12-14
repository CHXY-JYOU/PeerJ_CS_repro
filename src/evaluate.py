# -*- coding: utf-8 -*-
"""Evaluation utilities: retrieval metrics (Recall@10, nDCG@10), generation
metrics (ROUGE-L, BLEU, BERTScore, keyword accuracy) and an LLM-as-a-Judge
five-dimension score, following the LexRAG evaluation protocol.
"""
import json
import math

from . import config

# Prompt used by the LLM-as-a-Judge scorer; the text lives in
# prompts/judge_quality.txt and is Chinese by design (see llm_judge).
_JUDGE_TEMPLATE = config.read_template("judge_quality.txt")


# ============ Retrieval metrics ============
def build_relevant_map(convs, law_library=None):
    """Return {(conv_id, turn): [relevant provision ids]}.

    The expert annotations in `article` are provision names (for example
    "<Civil Code>, Article 428"). They are mapped to provision ids through the
    law library `name` -> `id` table so that they align with the ids returned
    by the retriever.
    """
    if law_library is None:
        with open(config.LAW_LIBRARY_PATH, "r", encoding="utf-8") as f:
            law_library = [json.loads(line) for line in f if line.strip()]
    name2id = {law.get("name", ""): law.get("id") for law in law_library}
    rel = {}
    for conv in convs:
        cid = conv.get("id", conv.get("conv_id", ""))
        for t, rnd in enumerate(conv.get("rounds", []), start=1):
            ids = [name2id.get(a) for a in (rnd.get("article") or [])]
            ids = [i for i in ids if i is not None]
            rel[(cid, t)] = ids
    return rel


def recall_at_k(retrieved_ids, relevant_ids, k=config.TOP_K):
    if not relevant_ids:
        return 0.0
    hit = len(set(retrieved_ids[:k]) & set(relevant_ids))
    return hit / len(relevant_ids)


def ndcg_at_k(retrieved_ids, relevant_ids, k=config.TOP_K):
    rel = set(relevant_ids)
    dcg = 0.0
    for i, rid in enumerate(retrieved_ids[:k]):
        if rid in rel:
            dcg += 1.0 / math.log2(i + 2)
    # IDCG: the ideal ordering.
    n = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n))
    return dcg / idcg if idcg > 0 else 0.0


# ============ Generation metrics ============
def rouge_l(cand, ref):
    """ROUGE-L: F1 of the longest common subsequence (character-level)."""
    m, n = len(cand), len(ref)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if cand[i - 1] == ref[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2 * prec * rec / (prec + rec)


def bleu(cand, ref, n=4):
    """A compact BLEU implementation (uniform n-gram precision plus brevity
    penalty); Chinese text is split into characters."""
    cand_toks = list(cand.replace(" ", ""))
    ref_toks = list(ref.replace(" ", ""))
    if not cand_toks:
        return 0.0
    precisions = []
    for k in range(1, n + 1):
        c_ng = [tuple(cand_toks[i:i + k]) for i in range(len(cand_toks) - k + 1)]
        r_ng = set(tuple(ref_toks[i:i + k]) for i in range(len(ref_toks) - k + 1))
        if not c_ng:
            precisions.append(0.0)
            continue
        hit = sum(1 for g in c_ng if g in r_ng)
        precisions.append(hit / len(c_ng))
    # Geometric mean with brevity penalty.
    if any(p == 0 for p in precisions):
        bp = math.exp(1 - len(ref_toks) / len(cand_toks)) if len(cand_toks) < len(ref_toks) else 1.0
        return bp * math.exp(sum(math.log(p + 1e-9) for p in precisions) / n)
    bp = math.exp(1 - len(ref_toks) / len(cand_toks)) if len(cand_toks) < len(ref_toks) else 1.0
    return bp * math.exp(sum(math.log(p) for p in precisions) / n)


def bertscore(cand, ref):
    """BERTScore wrapper; computation is delegated to bert_score (see
    requirements.txt)."""
    from bert_score import score as bscore
    P, R, F1 = bscore([cand], [ref], lang="zh", verbose=False)
    return float(F1[0])


def keyword_accuracy(cand, keywords):
    """Expert keyword coverage: number of keywords matched / total keywords."""
    if not keywords:
        return 0.0
    hit = sum(1 for kw in keywords if kw in cand)
    return hit / len(keywords)


# ============ LLM-as-a-Judge ============
def llm_judge(question, response, reference):
    """Five-dimension score (1-10): relevance, legality, completeness,
    readability and helpfulness.

    Follows LexRAG: chain-of-thought reasoning, a reference answer, and the
    mean of the five dimensions.

    The judge prompt (prompts/judge_quality.txt) is written in Chinese because
    the responses being scored are Chinese; the template is kept verbatim so
    that scores are comparable with the published protocol. The template holds
    the literal JSON braces, so the three fields are filled by plain string
    substitution rather than str.format.
    """
    from openai import OpenAI
    client = OpenAI(api_key=config.DASHSCOPE_API_KEY,
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
    prompt = (_JUDGE_TEMPLATE
              .replace("{question}", question)
              .replace("{reference}", reference)
              .replace("{response}", response))
    resp = client.chat.completions.create(
        model=config.JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0, max_tokens=256,
    )
    text = resp.choices[0].message.content.strip()
    # Extract the JSON object from the reply.
    start, end = text.find("{"), text.rfind("}")
    import json as _json
    d = _json.loads(text[start:end + 1]) if start >= 0 else {"avg": 0.0}
    return d


# ============ Batch evaluation ============
def evaluate_retrieval(results, relevant_map, k=config.TOP_K):
    """results: list of {conv_id, turn, retrieved: [ids]};
    relevant_map: (conv_id, turn) -> [ids]."""
    recalls, ndcgs = [], []
    for r in results:
        rel = relevant_map.get((r["conv_id"], r["turn"]), [])
        recalls.append(recall_at_k(r["retrieved"], rel, k))
        ndcgs.append(ndcg_at_k(r["retrieved"], rel, k))
    return {"recall@10": sum(recalls) / len(recalls), "ndcg@10": sum(ndcgs) / len(ndcgs)}