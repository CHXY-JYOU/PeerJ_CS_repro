# -*- coding: utf-8 -*-
"""Retriever wrappers: dense retrieval with BAAI/bge-large-zh-v1.5
(sentence-transformers, optional faiss) and BM25 (self-contained Okapi
implementation).

The LexRAG toolkit provides its own retrievers; a light-weight reimplementation
is used here so that the package runs without that dependency.
"""
import json
import os
import numpy as np

from . import config


class DenseRetriever:
    """BAAI/bge-large-zh-v1.5 embeddings with inner-product search."""

    def __init__(self, laws, embedder=None, law_vectors=None):
        self.laws = laws
        self.ids = [law.get("id", law.get("law_id", i)) for i, law in enumerate(laws)]
        self.names = [law.get("name", law.get("title", "")) for law in laws]
        self.texts = [n + config.LAW_SEPARATOR + law.get("content", "") for n, law in zip(self.names, laws)]
        self.embedder = embedder or self._default_embedder()
        self.law_vectors = law_vectors
        self.index = None
        self._build_index()

    def id_to_name(self, id_):
        """Map a retrieved id back to the provision name (for comparison with
        the expert annotations)."""
        return self.names[id_] if isinstance(id_, int) and 0 <= id_ < len(self.names) else str(id_)

    def _default_embedder(self):
        from sentence_transformers import SentenceTransformer
        # Prefer the local directory populated by ModelScope; otherwise use the
        # hub, respecting the HF_ENDPOINT mirror.
        # bge-large-zh-v1.5 needs no remote code; trust_remote_code is kept only
        # for backwards compatibility and is harmless.
        local = config.EMBED_MODEL_LOCAL_DIR
        if os.path.isdir(local):
            print(f"[retrieve] Loading embedding model from local directory: {local}")
            return SentenceTransformer(local, trust_remote_code=True)
        print(f"[retrieve] Loading embedding model from HuggingFace: {config.EMBED_MODEL}")
        return SentenceTransformer(config.EMBED_MODEL, trust_remote_code=True)

    def _build_index(self):
        if self.law_vectors is None:
            self.law_vectors = self._load_or_encode()
        self.law_vectors = np.asarray(self.law_vectors, dtype="float32")
        # faiss has no wheel for Python 3.14, so a numpy inner-product search is
        # used as a fallback (17k x 1536 takes milliseconds).
        try:
            import faiss
            self.index = faiss.IndexFlatIP(self.law_vectors.shape[1])
            self.index.add(self.law_vectors)
            self._use_faiss = True
        except ImportError:
            self.index = None
            self._use_faiss = False

    def _load_or_encode(self):
        """Provision-vector cache: encoded once and stored as .npy, then loaded
        in seconds (encoding 17k provisions on CPU takes 30-60 minutes)."""
        cache_dir = os.path.join(config.PROJECT_ROOT, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, "law_vectors_dense.npy")
        if os.path.exists(cache_path):
            cached = np.load(cache_path)
            if cached.shape[0] == len(self.texts) and cached.shape[1] == self.embedder.get_sentence_embedding_dimension():
                print(f"[retrieve] Loading cached provision vectors: {cache_path} ({cached.shape[0]} rows)")
                return cached
            print(f"[retrieve] Cached shape mismatch ({cached.shape}); re-encoding")
        print(f"[retrieve] Encoding {len(self.texts)} provisions (about 30-60 min on CPU, first run only) ...")
        vecs = self.embedder.encode(self.texts, normalize_embeddings=True,
                                    batch_size=64, show_progress_bar=True)
        vecs = np.asarray(vecs, dtype="float32")
        np.save(cache_path, vecs)
        print(f"[retrieve] Provision vectors cached: {cache_path}")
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
        """Public helper returning embeddings (used for the topic-shift feature)."""
        return np.asarray(self.embedder.encode(list(texts), normalize_embeddings=True), dtype="float32")


class BM25Retriever:
    """Lexical BM25 retrieval (self-contained Okapi implementation, used
    because bm25s has no wheel for Python 3.14)."""

    K1 = 1.5
    B = 0.75

    def __init__(self, laws, tokenizer=None):
        self.laws = laws
        self.ids = [law.get("id", law.get("law_id", i)) for i, law in enumerate(laws)]
        self.names = [law.get("name", law.get("title", "")) for law in laws]
        self.texts = [n + config.LAW_SEPARATOR + law.get("content", "") for n, law in zip(self.names, laws)]
        if tokenizer is None:
            try:
                import jieba
                self.tokenizer = lambda t: [w for w in jieba.cut(t) if w.strip()]
            except ImportError:
                self.tokenizer = lambda t: [w for w in t.replace(config.LAW_SEPARATOR, " ").split()]
        else:
            self.tokenizer = tokenizer
        self._build_index()

    def id_to_name(self, id_):
        """Map a retrieved id back to the provision name (for comparison with
        the expert annotations)."""
        return self.names[id_] if isinstance(id_, int) and 0 <= id_ < len(self.names) else str(id_)

    def _build_index(self):
        self.corpus_tokens = [self.tokenizer(t) for t in self.texts]
        self.N = len(self.corpus_tokens)
        self.dl = [len(d) for d in self.corpus_tokens]
        self.avgdl = sum(self.dl) / max(self.N, 1)
        # Document frequency and an inverted index (only documents containing
        # the term are visited at query time).
        df, postings = {}, {}
        for i, doc in enumerate(self.corpus_tokens):
            for w in set(doc):
                df[w] = df.get(w, 0) + 1
                postings.setdefault(w, []).append(i)
        self.df, self.postings = df, postings
        # Pre-compute term frequencies for each document.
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
    """Factory: kind is one of {"dense", "bm25"}."""
    if laws is None:
        with open(config.LAW_LIBRARY_PATH, "r", encoding="utf-8") as f:
            laws = [json.loads(line) for line in f if line.strip()]
    if kind == "dense":
        return DenseRetriever(laws)
    return BM25Retriever(laws)