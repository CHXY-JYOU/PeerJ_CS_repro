# -*- coding: utf-8 -*-
"""评估：检索指标（Recall@10 / nDCG@10）、生成指标（ROUGE-L / BLEU / BERTScore / 关键词准确率）、
LLM-as-a-Judge 五维评分。对齐 LexRAG 原论文协议。"""
import json
import math

from . import config


# ============ 检索指标 ============
def build_relevant_map(convs, law_library=None):
    """{(conv_id, turn): [相关法条 id 列表]}。
    专家标注 article 为法条名（《中华人民共和国民法典》第四百二十八条），
    经 law_library 的 name → id 映射转为法条 id，与检索器返回的 id 对齐。"""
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
    # IDCG：理想排序
    n = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n))
    return dcg / idcg if idcg > 0 else 0.0


# ============ 生成指标 ============
def rouge_l(cand, ref):
    """ROUGE-L（最长公共子序列的 F1 简化版，字符级近似）。"""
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
    """BLEU 简化版（均匀 n-gram 精度 + 简短惩罚），中文按字符切分。"""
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
    # 几何均值 + 简短惩罚
    if any(p == 0 for p in precisions):
        bp = math.exp(1 - len(ref_toks) / len(cand_toks)) if len(cand_toks) < len(ref_toks) else 1.0
        return bp * math.exp(sum(math.log(p + 1e-9) for p in precisions) / n)
    bp = math.exp(1 - len(ref_toks) / len(cand_toks)) if len(cand_toks) < len(ref_toks) else 1.0
    return bp * math.exp(sum(math.log(p) for p in precisions) / n)


def bertscore(cand, ref):
    """BERTScore 由外部库计算（见 requirements）。此处提供调用壳。"""
    from bert_score import score as bscore
    P, R, F1 = bscore([cand], [ref], lang="zh", verbose=False)
    return float(F1[0])


def keyword_accuracy(cand, keywords):
    """专家关键词覆盖率：命中关键词数 / 关键词总数。"""
    if not keywords:
        return 0.0
    hit = sum(1 for kw in keywords if kw in cand)
    return hit / len(keywords)


# ============ LLM-as-a-Judge ============
def llm_judge(question, response, reference):
    """五维评分（1–10）：相关性 / 合法性 / 完整性 / 可读性 / 帮助性。
    对齐 LexRAG：CoT + 参考答案 + 五维平均分。"""
    from openai import OpenAI
    client = OpenAI(api_key=config.DASHSCOPE_API_KEY,
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
    prompt = f"""请从五个维度评估法律咨询回答质量，每维 1-10 分：
维度：相关性、合法性、完整性、可读性、帮助性。

【问题】{question}
【参考答案】{reference}
【模型回答】{response}

请先简短推理，再输出 JSON 格式评分：
{{"relevance": n, "legality": n, "completeness": n, "readability": n, "helpfulness": n, "avg": n}}"""
    resp = client.chat.completions.create(
        model=config.JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0, max_tokens=256,
    )
    text = resp.choices[0].message.content.strip()
    # 提取 JSON
    start, end = text.find("{"), text.rfind("}")
    import json as _json
    d = _json.loads(text[start:end + 1]) if start >= 0 else {"avg": 0.0}
    return d


# ============ 批量评估 ============
def evaluate_retrieval(results, relevant_map, k=config.TOP_K):
    """results: list of {conv_id, turn, retrieved:[ids]}；relevant_map: (conv_id,turn)->[ids]"""
    recalls, ndcgs = [], []
    for r in results:
        rel = relevant_map.get((r["conv_id"], r["turn"]), [])
        recalls.append(recall_at_k(r["retrieved"], rel, k))
        ndcgs.append(ndcg_at_k(r["retrieved"], rel, k))
    return {"recall@10": sum(recalls) / len(recalls), "ndcg@10": sum(ndcgs) / len(ndcgs)}
