# -*- coding: utf-8 -*-
"""L5 BERT 层：优先加载中文 RoBERTa 情感模型；不可用时回退到字符 n-gram 模型。"""
from __future__ import annotations

import os

import joblib

from .analyzer import BaseAnalyzer, MODELS_DIR, clean_text, score_to_label, seg


class L5BERT(BaseAnalyzer):
    level = "L5"
    name = "BERT"
    description = "RoBERTa 中文情感模型；未安装/未下载模型时使用字符 n-gram 回退模型。"
    status = "(RoBERTa)"

    MODEL_NAME = os.environ.get(
        "SENTIMENT_BERT_MODEL", "uer/roberta-base-finetuned-jd-binary-chinese"
    )

    def __init__(self, models_dir=None):
        self.models_dir = models_dir or MODELS_DIR
        self.pipe = None
        self.bert_error = ""
        self.char_vec = None
        self.char_model = None
        self._load_fallback()

    def _load_fallback(self):
        p1 = self.models_dir / "char_tfidf.pkl"
        p2 = self.models_dir / "char_lr.pkl"
        if p1.exists() and p2.exists():
            self.char_vec = joblib.load(p1)
            self.char_model = joblib.load(p2)
            if self.char_vec is None or self.char_model is None:
                self.bert_error = "回退模型未训练"
        else:
            self.bert_error = "请先运行 python train_model.py"

    def _ensure_pipeline(self):
        if self.pipe is not None:
            return True
        if self.bert_error and not (self.char_vec and self.char_model):
            return False
        try:
            from transformers import pipeline

            self.pipe = pipeline(
                "sentiment-analysis",
                model=self.MODEL_NAME,
                tokenizer=self.MODEL_NAME,
                top_k=None,
            )
            self.status = "(RoBERTa)"
            self.bert_error = ""
            return True
        except Exception as exc:
            self.bert_error = f"BERT 未加载：{exc}"
            self.status = "(RoBERTa回退)"
            return False

    def _fallback_score(self, text: str) -> float:
        if self.char_vec is not None and self.char_model is not None:
            clean = clean_text(text, keep_space=True).lower()
            # 与 train_model.py 中 analyzer='char', ngram_range=(1,3) 保持一致
            x = self.char_vec.transform([clean])
            if hasattr(self.char_model, "predict_proba"):
                return float(self.char_model.predict_proba(x)[0][1])
            d = float(self.char_model.decision_function(x)[0])
            import math
            return 1.0 / (1.0 + math.exp(-d))
        # 最后兜底：词典层得分
        from .l2_dict import L2Dictionary
        return L2Dictionary().analyze(text)["score"]

    def _analyze(self, text: str) -> dict:
        if not self._ensure_pipeline():
            score = self._fallback_score(text)
            words = seg(text)
            return {
                "score": score,
                "label": score_to_label(score),
                "status": self.status,
                "evidence": (
                    f"未加载 RoBERTa（{self.bert_error}），使用字符 n-gram 回退模型。\n"
                    f"分词：{' / '.join(words[:30])}，正面概率 {score:.4f}。"
                ),
            }
        try:
            result = self.pipe(text)
            # pipeline top_k 可能返回列表
            if isinstance(result, list) and result and isinstance(result[0], dict):
                scores = {}
                for item in result:
                    lab = str(item.get("label", "")).lower()
                    sc = float(item.get("score", 0.0))
                    scores[lab] = sc
                    scores[item.get("label", lab)] = sc
                # 尝试常见正负标签
                pos = 0.0
                for key, sc in scores.items():
                    k = str(key).lower()
                    if k in {"positive", "pos", "1", "正面", "好评", "label_1", "1 star"}:
                        pos = max(pos, sc)
                neg = 0.0
                for key, sc in scores.items():
                    k = str(key).lower()
                    if k in {"negative", "neg", "0", "负面", "差评", "label_0", "0 star"}:
                        neg = max(neg, sc)
                if pos + neg > 0:
                    score = pos / (pos + neg)
                else:
                    first = result[0]
                    lab = str(first.get("label", "")).lower()
                    score = float(first.get("score", 0.5))
                    if lab in {"negative", "neg", "0", "负面", "差评", "label_0"}:
                        score = 1 - score
            else:
                lab = str(result.get("label", "")).lower()
                score = float(result.get("score", 0.5))
                if lab in {"negative", "neg", "0", "负面", "差评", "label_0"}:
                    score = 1 - score
            return {
                "score": score,
                "label": score_to_label(score),
                "status": "(RoBERTa)",
                "evidence": f"RoBERTa 模型原始输出：{result}，正面概率 {score:.4f}。",
            }
        except Exception as exc:
            score = self._fallback_score(text)
            return {
                "score": score,
                "label": score_to_label(score),
                "status": "(RoBERTa回退)",
                "evidence": f"RoBERTa 推理失败（{exc}），已回退到字符 n-gram 模型，正面概率 {score:.4f}。",
            }

