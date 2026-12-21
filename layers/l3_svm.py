# -*- coding: utf-8 -*-
"""L3 模型微调层：TF-IDF(3000) + 线性核 SVM。"""
from __future__ import annotations

import joblib

from .analyzer import BaseAnalyzer, MODELS_DIR, score_to_label, seg, sigmoid


class L3SVM(BaseAnalyzer):
    level = "L3"
    name = "模型微调"
    description = "用豆瓣高分/低分电影的剧情简介训练 TF-IDF(3000)+线性核 SVM。"
    status = "(SVM)"

    def __init__(self, models_dir=None):
        self.models_dir = models_dir or MODELS_DIR
        self.vectorizer = None
        self.model = None
        self.load()

    def load(self):
        p1 = self.models_dir / "tfidf.pkl"
        p2 = self.models_dir / "svm.pkl"
        if p1.exists() and p2.exists():
            self.vectorizer = joblib.load(p1)
            self.model = joblib.load(p2)
            self.status = "(SVM)"
        else:
            self.status = "(SVM未训练)"

    def _analyze(self, text: str) -> dict:
        if self.vectorizer is None or self.model is None:
            return {
                "score": 0.5,
                "label": "中性",
                "status": "请先运行 python train_model.py",
                "evidence": "模型文件不存在，请先运行 python train_model.py 训练 SVM。",
            }
        words = seg(text)
        joined = " ".join(words)
        x = self.vectorizer.transform([joined])
        hit = x.nnz
        if hasattr(self.model, "predict_proba"):
            proba = float(self.model.predict_proba(x)[0][1])
            evidence = f"TF-IDF 命中 {hit} 个特征词，SVM 正面概率 {proba:.4f}。"
        else:
            d = float(self.model.decision_function(x)[0])
            proba = sigmoid(d)
            evidence = f"TF-IDF 命中 {hit} 个特征词，SVM 决策值 {d:.4f}，映射正面概率 {proba:.4f}。"
        return {"score": proba, "label": score_to_label(proba), "evidence": evidence}
