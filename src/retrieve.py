# -*- coding: utf-8 -*-
"""检索器封装：GTE dense（sentence-transformers + faiss）与 BM25（bm25s）。
LexRAG 原工具已实现；这里提供轻量复刻，也可直接调用 LexiT 的 RetrieverPipeline。"""
import json
import os
import numpy as np

from . import config


class DenseRetriever:
    """BAAI/bge-large-zh-v1.5 嵌入 + 向量内积检索。"""

    def __init__(self, laws, embedder=None, law_vectors=None):
        self.laws = laws
        self.ids = [law.get("id", law.get("law_id", i)) for i, law in enumerate(laws)]
        self.names = [law.get("name", law.get("title", "")) for law in laws]
        self.texts = [n + "。" + law.get("content", "") for n, law in zip(self.names, laws)]
        self.embedder = embedder or self._default_embedder()
        self.law_vectors = law_vectors
        self.index = None
        self._build_index()

    def id_to_name(self, id_):
        """检索 id → 法条名（用于与专家标注比对）。"""
        return self.names[id_] if isinstance(id_, int) and 0 <= id_ < len(self.names) else str(id_)

    def _default_embedder(self):
        from sentence_transformers import SentenceTransformer
        # 优先本地目录（ModelScope 已下载）；否则走 HF（尊重 HF_ENDPOINT 镜像）
        # bge-large-zh-v1.5 无 remote code，trust_remote_code 仅为兼容旧注释保留（无害）
        local = config.EMBED_MODEL_LOCAL_DIR
        if os.path.isdir(local):
            print(f"[retrieve] 从本地加载嵌入模型: {local}")
            return SentenceTransformer(local, trust_remote_code=True)
        print(f"[retrieve] 从 HuggingFace 加载嵌入模型: {config.EMBED_MODEL}")
        return SentenceTransformer(config.EMBED_MODEL, trust_remote_code=True)

    def _build_index(self):
        if self.law_vectors is None:
            self.law_vectors = self._load_or_encode()
        self.law_vectors = np.asarray(self.law_vectors, dtype="float32")
        # faiss 在 Python 3.14 无 wheel；用 numpy 暴力内积检索兜底（17k×1536 毫秒级）
        try:
            import faiss
            self.index = faiss.IndexFlatIP(self.law_vectors.shape[1])
            self.index.add(self.law_vectors)
            self._use_faiss = True
        except ImportError:
            self.index = None
            self._use_faiss = False

    def _load_or_encode(self):
        """法条向量缓存：首次编码后存 npy，后续秒级加载（CPU 编码 17k 条需 30-60 分钟）。"""
        cache_dir = os.path.join(config.PROJECT_ROOT, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, "law_vectors_dense.npy")
        if os.path.exists(cache_path):
            cached = np.load(cache_path)
            if cached.shape[0] == len(self.texts) and cached.shape[1] == self.embedder.get_sentence_embedding_dimension():
                print(f"[retrieve] 加载法条向量缓存: {cache_path} ({cached.shape[0]} 条)")
                return cached
            print(f"[retrieve] 缓存维度不匹配（{cached.shape}），重新编码")
        print(f"[retrieve] 编码 {len(self.texts)} 条法条（CPU 约 30-60 分钟，仅首次）...")
        vecs = self.embedder.encode(self.texts, normalize_embeddings=True,
                                    batch_size=64, show_progress_bar=True)
        vecs = np.asarray(vecs, dtype="float32")
        np.save(cache_path, vecs)
        print(f"[retrieve] 法条向量已缓存: {cache_path}")
        return vecs

    def search(self, query, k=config.TOP_K):
        qv = np.asarray(self.embedder.encode([query], normalize_embeddings=True), dtype="float32")
        if self._use_faiss:
            scores, idx = self.index.search(qv, k)
            return [self.ids[i] for i in idx[0]]
        scores = self.law_vectors @ qv.T
        idx = np.argsort(-scores, axis=0)[:k, 0]
        return [self.ids[i] for i in idx]

    def embed(self, texts):
        """对外暴露：返回向量（用于话题跳转属性）。"""
        return np.asarray(self.embedder.encode(list(texts), normalize_embeddings=True), dtype="float32")


class BM25Retriever:
    """BM25 稀疏检索（内置轻量 okapi 实现，避免 bm25s 在 Python 3.14 无 wheel）。"""

    K1 = 1.5
    B = 0.75

    def __init__(self, laws, tokenizer=None):
        self.laws = laws
        self.ids = [law.get("id", law.get("law_id", i)) for i, law in enumerate(laws)]
        self.names = [law.get("name", law.get("title", "")) for law in laws]
        self.texts = [n + "。" + law.get("content", "") for n, law in zip(self.names, laws)]
        if tokenizer is None:
            try:
                import jieba
                self.tokenizer = lambda t: [w for w in jieba.cut(t) if w.strip()]
            except ImportError:
                self.tokenizer = lambda t: [w for w in t.replace("。", " ").split()]
        else:
            self.tokenizer = tokenizer
        self._build_index()

    def id_to_name(self, id_):
        """检索 id → 法条名（用于与专家标注比对）。"""
        return self.names[id_] if isinstance(id_, int) and 0 <= id_ < len(self.names) else str(id_)

    def _build_index(self):
        self.corpus_tokens = [self.tokenizer(t) for t in self.texts]
        self.N = len(self.corpus_tokens)
        self.dl = [len(d) for d in self.corpus_tokens]
        self.avgdl = sum(self.dl) / max(self.N, 1)
        # 文档频率 + 倒排索引（只遍历含词的文档）
        df, postings = {}, {}
        for i, doc in enumerate(self.corpus_tokens):
            for w in set(doc):
                df[w] = df.get(w, 0) + 1
                postings.setdefault(w, []).append(i)
        self.df, self.postings = df, postings
        # 预存每文档词频
        self.tf = [self._count(doc) for doc in self.corpus_tokens]

    @staticmethod
    def _count(doc):
        c = {}
        for w in doc:
            c[w] = c.get(w, 0) + 1
        return c

    def _idf(self, w):
        n = self.df.get(w, 0)
        return float(np.log(1 + (self.N - n + 0.5) / (n + 0.5)))

    def search(self, query, k=config.TOP_K):
        q_terms = set(self.tokenizer(query))
        if not q_terms:
            return self.ids[:k]
        scores = np.zeros(self.N, dtype="float64")
        for w in q_terms:
            idf = self._idf(w)
            if idf == 0.0:
                continue
            for i in self.postings.get(w, []):
                tf = self.tf[i].get(w, 0)
                denom = tf + self.K1 * (1 - self.B + self.B * self.dl[i] / self.avgdl)
                scores[i] += idf * (tf * (self.K1 + 1)) / denom
        idx = np.argsort(-scores)[:k]
        return [self.ids[i] for i in idx]


def load_retriever(kind="dense", laws=None):
    """工厂：kind ∈ {"dense", "bm25"}。"""
    if laws is None:
        with open(config.LAW_LIBRARY_PATH, "r", encoding="utf-8") as f:
            laws = [json.loads(line) for line in f if line.strip()]
    if kind == "dense":
        return DenseRetriever(laws)
    return BM25Retriever(laws)
