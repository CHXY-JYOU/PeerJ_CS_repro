# -*- coding: utf-8 -*-
"""决策器：Rule-Router 与 LR-Router。
标签构造（零人工标注）：对每条查询，若 Recall@10(R2) - Recall@10(R0) > 0 则改写有益（label=1）。
对话级划分防泄漏：同一对话的全部查询只进训练或测试集。"""
import numpy as np

from . import config

FEATURE_NAMES = ["coref", "ellip", "ambig", "shift", "turn"]


def make_features(rows):
    """rows: 属性计算输出。返回 (X, meta)，meta 含 conv_id/turn 供划分。"""
    X, meta = [], []
    for r in rows:
        X.append([r.get("coref", 0.0), r.get("ellip", 0.0), r.get("ambig", 0.0),
                  r.get("shift", 0.0), float(r.get("turn", 1))])
        meta.append({"conv_id": r.get("conv_id"), "turn": r.get("turn")})
    return np.asarray(X, dtype="float32"), meta


def build_labels(delta_recall):
    """delta_recall: (conv_id, turn) -> Recall10(R2)-Recall10(R0)"""
    labels = {}
    for key, d in delta_recall.items():
        labels[key] = 1.0 if d > 0 else 0.0
    return labels


def dialogue_split(meta, ratio=config.TEST_RATIO, seed=config.SEED):
    """对话级划分：返回 (train_idx, test_idx)"""
    rng = np.random.RandomState(seed)
    conv_ids = sorted(set(m["conv_id"] for m in meta))
    rng.shuffle(conv_ids)
    n_test = max(1, int(len(conv_ids) * ratio))
    test_convs = set(conv_ids[:n_test])
    train_idx = [i for i, m in enumerate(meta) if m["conv_id"] not in test_convs]
    test_idx = [i for i, m in enumerate(meta) if m["conv_id"] in test_convs]
    return train_idx, test_idx


class RuleRouter:
    """规则版：论文 1 归因系数固化为阈值。
    默认规则（示例，实际阈值由论文 1 结果替换）：
    改写触发条件 = (coref > 0.15) 或 (turn >= 3 且 ellip > 0.5) 或 (ambig > 1.5)"""

    def __init__(self, coref_th=0.15, ellip_th=0.5, ambig_th=1.5, late_turn=3):
        self.coref_th = coref_th
        self.ellip_th = ellip_th
        self.ambig_th = ambig_th
        self.late_turn = late_turn

    def predict(self, x):
        coref, ellip, ambig, shift, turn = x
        if coref > self.coref_th:
            return 1
        if turn >= self.late_turn and ellip > self.ellip_th:
            return 1
        if ambig > self.ambig_th:
            return 1
        return 0

    def predict_proba(self, X):
        return np.asarray([[0.5, self.predict(x)] for x in X], dtype="float32")


class LRRouter:
    """逻辑回归版：拟合 P(改写有益 | 五属性 + 轮次)。"""

    def __init__(self):
        from sklearn.linear_model import LogisticRegression
        self.model = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced")

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X, threshold=0.5):
        return (self.model.predict_proba(X)[:, 1] >= threshold).astype(int)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def feature_importance(self):
        return dict(zip(FEATURE_NAMES, self.model.coef_[0].tolist()))


def make_router(kind=config.ROUTER_TYPE, **kwargs):
    if kind == "rule":
        return RuleRouter(**kwargs)
    return LRRouter()


# ============ 路由应用 ============
def apply_router(router, X, meta):
    """输出每条查询是否触发改写（1=改写走 R2，0=不改写走 R0）。"""
    if isinstance(router, RuleRouter):
        return np.asarray([router.predict(x) for x in X], dtype=int)
    return router.predict(X)


# ============ 路由质量指标 ============
def router_metrics(y_true, y_pred, proba=None):
    """触发率、AUC、Brier 分数、命中率（触发且真实有益的占比）。"""
    from sklearn.metrics import roc_auc_score, brier_score_loss
    n = len(y_true)
    n_trigger = int(np.sum(y_pred))
    n_no_trigger = n - n_trigger
    hit = sum(1 for t, p in zip(y_true, y_pred) if p == 1 and t == 1)
    miss = sum(1 for t, p in zip(y_true, y_pred) if p == 0 and t == 1)
    metrics = {
        "n": n,
        "trigger_rate": float(n_trigger) / n if n > 0 else 0.0,
        "hit_rate": float(hit) / n_trigger if n_trigger > 0 else 0.0,
        "miss_rate": float(miss) / n_no_trigger if n_no_trigger > 0 else 0.0,
    }
    if proba is not None and len(set(y_true)) > 1:
        metrics["auc"] = float(roc_auc_score(y_true, proba))
        metrics["brier"] = float(brier_score_loss(y_true, proba))
    return metrics
