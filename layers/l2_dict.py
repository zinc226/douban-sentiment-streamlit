# -*- coding: utf-8 -*-
"""L2 词典增强层：正负情感词典 + 统计得到的高/低分电影特征词。"""
from __future__ import annotations

import json

from .analyzer import BaseAnalyzer, MODELS_DIR, score_to_label, seg, sigmoid

# 没有训练词典时的兜底正/负情感词
BASE_POS = set("""
精彩 好看 经典 完美 震撼 优秀 出色 细腻 惊喜 泪目 治愈 幽默 紧凑 在线 神作 推荐 喜欢 赞 燃 动人 温暖 感人 良心 诚意 流畅 高级 惊艳 炸裂 封神 绝绝子 yyds 好听 漂亮 自然 真实 深刻 有深度 引人入胜 扣人心弦 回味无穷 全程无尿点 演技在线 剧情紧凑 反转精彩
""".split())
BASE_NEG = set("""
拖沓 漏洞 浪费 烂片 无聊 失望 尴尬 糟糕 难看 狗血 混乱 生硬 浮夸 毁 差 差评 烂 吐槽 无趣 平庸 老套 套路 注水 崩 崩塌 侮辱 智商 催眠 睡着 出戏 虚假 造作 拉胯 翻车 尬 尴尬癌 失望透顶 逻辑混乱 漏洞百出 浪费时间 看不下去 想离场 想快进 太差 太烂
""".split())


def _load_lexicon() -> tuple[set[str], set[str]]:
    pos, neg = set(BASE_POS), set(BASE_NEG)
    p = MODELS_DIR / "lexicon.json"
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            pos |= set(data.get("positive", []))
            neg |= set(data.get("negative", []))
        except Exception:
            pass
    return pos, neg


class L2Dictionary(BaseAnalyzer):
    level = "L2"
    name = "词典增强"
    description = "正/负情感词典命中计数，并用 Sigmoid 映射为正面概率。"
    status = "(词典)"

    def _analyze(self, text: str) -> dict:
        pos, neg = _load_lexicon()
        words = seg(text)
        if not words:
            return {"score": 0.5, "label": "中性", "evidence": "分词后无有效词，返回中性 0.5。"}
        pos_hits = [w for w in words if w in pos]
        neg_hits = [w for w in words if w in neg]
        p, n = len(pos_hits), len(neg_hits)
        if p + n == 0:
            score = 0.5
            label = "中性"
        else:
            # 命中差越大得分越极端
            score = sigmoid(2.2 * (p - n) / (p + n))
            label = score_to_label(score)
        evidence = (
            f"分词：{' / '.join(words[:40])}\n"
            f"正面命中({p})：{'、'.join(pos_hits) or '无'}\n"
            f"负面命中({n})：{'、'.join(neg_hits) or '无'}"
        )
        return {"score": score, "label": label, "evidence": evidence}
