# -*- coding: utf-8 -*-
"""L0 基线层：SnowNLP 原始情感得分，不做任何预处理。"""
from __future__ import annotations

from .analyzer import BaseAnalyzer, score_to_label

try:
    from snownlp import SnowNLP
    _HAS_SNOWNLP = True
except Exception:
    _HAS_SNOWNLP = False


class L0Baseline(BaseAnalyzer):
    level = "L0"
    name = "基线"
    description = "直接把原文交给 SnowNLP，测试未清洗文本的得分。"
    status = "(基线)"

    def _analyze(self, text: str) -> dict:
        if not _HAS_SNOWNLP:
            return {"score": 0.5, "status": "SnowNLP未安装", "evidence": "缺少 snownlp 库，返回中性 0.5。"}
        s = SnowNLP(text or "")
        score = float(s.sentiments)
        return {
            "score": score,
            "label": score_to_label(score),
            "evidence": f"SnowNLP 原始得分 {score:.4f}；未做清洗，标点、口语噪声会直接影响结果。",
        }
