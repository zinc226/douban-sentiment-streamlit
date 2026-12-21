# -*- coding: utf-8 -*-
"""L1 预处理优化层：先清洗再交给 SnowNLP。"""
from __future__ import annotations

from .analyzer import BaseAnalyzer, clean_text, score_to_label

try:
    from snownlp import SnowNLP
    _HAS_SNOWNLP = True
except Exception:
    _HAS_SNOWNLP = False


class L1Preprocess(BaseAnalyzer):
    level = "L1"
    name = "预处理优化"
    description = "去除 URL/HTML/表情/多余标点，只保留中英文后再用 SnowNLP。"
    status = "(预处理)"

    def _analyze(self, text: str) -> dict:
        cleaned = clean_text(text, keep_space=True)
        if not _HAS_SNOWNLP:
            return {"score": 0.5, "status": "SnowNLP未安装", "evidence": f"清洗后文本：{cleaned[:80]}"}
        score = float(SnowNLP(cleaned).sentiments)
        return {
            "score": score,
            "label": score_to_label(score),
            "evidence": f"清洗后文本：{cleaned[:100]}\nSnowNLP 得分 {score:.4f}。",
        }
