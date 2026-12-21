# -*- coding: utf-8 -*-
"""公共文本处理与情感层基类。"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

try:
    import jieba
    _HAS_JIEBA = True
except Exception:
    _HAS_JIEBA = False

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# 常见中文停用词（可自行补充到 data/stopwords.txt）
BUILTIN_STOPWORDS = set("""
的 了 是 我 你 他 她 它 们 这 那 有 在 不 也 就 都 而 及 与 或 和 一个 没有 我们 你们 他们 她们 它们 自己 什么 怎么 为什么 因为 所以 但是 如果 虽然 然而 于是 然后 接着 还 又 再 才 刚 已经 正在 把 被 让 给 对 从 向 往 到 于 之 其 该 此 很 太 更 最 非常 比较 特别 相当 一点 些 多 少 几 每 各 某 另 别 有的 没 能 会 可以 应该 需要 想 要 觉得 认为 知道 看见 听 说 做 来 去 上 下 里 外 中 内 前 后 左 右 过 着 了 吗 呢 吧 啊 呀 哦 嗯 呀 等 等等 例如 比如 以及 并 且 但 而 只 却 真 好 坏 高 低 大 小 新 旧 一 二 三 四 五 六 七 八 九 十 百 千 万 第 个 年 月 日 时 分 秒 今天 明天 昨天 现在 电影 影片 片子 一部 这部 观众 导演 演员 剧情 故事 角色 片 人
""".split())

STOPWORDS = set(BUILTIN_STOPWORDS)


def load_stopwords(path: Path | None = None) -> set[str]:
    """合并内置停用词和 data/stopwords.txt（如果存在）。"""
    global STOPWORDS
    p = path or (DATA_DIR / "stopwords.txt")
    if p.exists():
        STOPWORDS |= set(p.read_text(encoding="utf-8").split())
    return STOPWORDS


def clean_text(text: str, keep_space: bool = False) -> str:
    """基础文本清洗：去 URL、HTML、表情标签，只保留中文/英文/数字。"""
    if not text or not isinstance(text, str):
        return ""
    text = str(text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]+", " " if keep_space else " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    text = re.sub(r"\s+", " " if keep_space else "", text).strip()
    return text


def seg(text: str, remove_stop: bool = True) -> list[str]:
    """中文分词，jieba 不可用时退化为单字切分。"""
    load_stopwords()
    text = clean_text(text, keep_space=True)
    if not text:
        return []
    if _HAS_JIEBA:
        words = [w.strip().lower() for w in jieba.lcut(text) if w.strip()]
    else:
        words = [ch for ch in text if ch.strip()]
    if remove_stop:
        words = [w for w in words if w not in STOPWORDS and len(w) > 1]
    return words


def score_to_label(score: float) -> str:
    """把 [0,1] 正面概率转换为 正面/负面/中性。"""
    if score >= 0.55:
        return "正面"
    if score <= 0.45:
        return "负面"
    return "中性"


def sigmoid(x: float) -> float:
    try:
        import math
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


class BaseAnalyzer:
    """所有情感分析层统一接口。"""

    level: str = "L0"
    name: str = "基线"
    description: str = ""
    status: str = "ok"

    def analyze(self, text: str) -> dict:
        t0 = time.perf_counter()
        result = self._analyze(text)
        elapsed = (time.perf_counter() - t0) * 1000
        score = float(result.get("score", 0.5))
        label = result.get("label") or score_to_label(score)
        result.update(
            {
                "level": self.level,
                "name": self.name,
                "description": self.description,
                "status": result.get("status", self.status),
                "score": round(score, 4),
                "label": label,
                "耗时": f"{elapsed:.1f} ms",
                "elapsed_ms": round(elapsed, 2),
            }
        )
        return result

    def _analyze(self, text: str) -> dict:
        raise NotImplementedError
