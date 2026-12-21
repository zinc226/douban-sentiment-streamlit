# -*- coding: utf-8 -*-
"""L4 融合模型层：SnowNLP 得分 + 词典得分 + TF-IDF 线性核 SVM 概率加权融合。"""
from __future__ import annotations

from .analyzer import BaseAnalyzer, score_to_label
from .l0_baseline import L0Baseline
from .l2_dict import L2Dictionary
from .l3_svm import L3SVM


class L4Fusion(BaseAnalyzer):
    level = "L4"
    name = "融合模型"
    description = "SnowNLP 0.35 + 词典 0.20 + TF-IDF(3000)-线性核SVM 0.45。"
    status = "(融合)"

    def __init__(self):
        self.l0 = L0Baseline()
        self.l2 = L2Dictionary()
        self.l3 = L3SVM()

    def _analyze(self, text: str) -> dict:
        r0 = self.l0.analyze(text)
        r2 = self.l2.analyze(text)
        r3 = self.l3.analyze(text)
        s0, s2, s3 = r0["score"], r2["score"], r3["score"]
        # SnowNLP 对中文短句有时会给出相反结果，用词典和 SVM 修正
        score = 0.35 * s0 + 0.20 * s2 + 0.45 * s3
        evidence = (
            f"SnowNLP 得分 {s0:.4f}（权重0.35）\n"
            f"词典增强得分 {s2:.4f}（权重0.20）\n"
            f"TF-IDF(3000)-线性核SVM 正面概率 {s3:.4f}（权重0.45）\n"
            f"融合得分 {score:.4f}"
        )
        return {"score": score, "label": score_to_label(score), "evidence": evidence}
