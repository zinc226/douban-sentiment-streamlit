# -*- coding: utf-8 -*-
"""六层级情感分析模型包。"""
from .analyzer import clean_text, score_to_label, seg
from .l0_baseline import L0Baseline
from .l1_preprocess import L1Preprocess
from .l2_dict import L2Dictionary
from .l3_svm import L3SVM
from .l4_fusion import L4Fusion
from .l5_bert import L5BERT


def create_all_analyzers():
    """按 L0-L5 创建分析器（可重复调用，SVM 等模型会复用已加载对象）。"""
    l0 = L0Baseline()
    l1 = L1Preprocess()
    l2 = L2Dictionary()
    l3 = L3SVM()
    l4 = L4Fusion()
    l5 = L5BERT()
    return [l0, l1, l2, l3, l4, l5]


__all__ = [
    "clean_text",
    "score_to_label",
    "seg",
    "L0Baseline",
    "L1Preprocess",
    "L2Dictionary",
    "L3SVM",
    "L4Fusion",
    "L5BERT",
    "create_all_analyzers",
]
