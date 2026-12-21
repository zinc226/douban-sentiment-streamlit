# -*- coding: utf-8 -*-
"""训练 L3 SVM 与 L5 回退模型，并生成 L2 情感词典。

运行：python train_model.py
数据：data/豆瓣电影.xlsx
标签规则：评分 >= 8 为正面(1)，评分 <= 5 为负面(0)，其余不参与二分类训练。
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from layers.analyzer import MODELS_DIR, clean_text, seg  # noqa: E402


def load_data():
    path = ROOT / "data" / "douban_movies.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件：{path}")
    df = pd.read_csv(path, compression="gzip", usecols=["电影名称", "评分", "剧情简介"])
    df = df[(df["评分"] > 0) & df["剧情简介"].notna()].copy()
    df["剧情简介"] = df["剧情简介"].astype(str).str.strip()
    df = df[df["剧情简介"] != ""]
    df["label"] = np.where(df["评分"] >= 8.0, 1, np.where(df["评分"] <= 5.0, 0, np.nan))
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    return df


def build_lexicon(texts, labels, out_path: Path, top_n: int = 600):
    """用对数几率比从高分/低分电影简介中抽取正负特征词。"""
    pos_counter: Counter = Counter()
    neg_counter: Counter = Counter()
    for text, lab in zip(texts, labels):
        target = pos_counter if lab == 1 else neg_counter
        target.update(seg(text))
    vocab = set(pos_counter) | set(neg_counter)
    pos_lex, neg_lex = [], []
    for word in vocab:
        a = pos_counter.get(word, 0)
        b = neg_counter.get(word, 0)
        if a + b < 5:
            continue
        # 平滑后的对数几率
        odds = math.log((a + 1.0) / (b + 1.0))
        if odds > 0.85:
            pos_lex.append((word, round(odds, 3), a, b))
        elif odds < -0.85:
            neg_lex.append((word, round(odds, 3), a, b))
    pos_lex.sort(key=lambda x: (-x[1], -x[2]))
    neg_lex.sort(key=lambda x: (x[1], -x[3]))
    positive = [x[0] for x in pos_lex[:top_n]]
    negative = [x[0] for x in neg_lex[:top_n]]
    out_path.write_text(
        json.dumps(
            {"positive": positive, "negative": negative},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"词典已保存：{out_path}（正面 {len(positive)} 词，负面 {len(negative)} 词）")
    return positive, negative


def train_svm(texts, labels):
    """TF-IDF(3000) + 线性核 SVM。"""
    joined = [" ".join(seg(t)) for t in texts]
    tfidf = TfidfVectorizer(
        max_features=3000,
        analyzer="word",
        token_pattern=r"\S+",
        lowercase=False,
    )
    X = tfidf.fit_transform(joined)
    y = np.asarray(labels)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = SVC(kernel="linear", probability=True, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print("\n=== L3 TF-IDF(3000)+线性核SVM ===")
    print(f"训练样本 {X_train.shape[0]}，测试样本 {X_test.shape[0]}，准确率 {acc:.4f}")
    print(classification_report(y_test, pred, target_names=["差评(<=5)", "好评(>=8)"], digits=4))
    return tfidf, model


def train_char_fallback(texts, labels):
    """L5 的轻量回退模型：字符 1-3 gram + 逻辑回归。"""
    cleaned = [clean_text(t, keep_space=True).lower() for t in texts]
    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        max_features=10000,
        lowercase=False,
    )
    X = vec.fit_transform(cleaned)
    y = np.asarray(labels)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print("\n=== L5 字符n-gram回退模型 ===")
    print(f"准确率 {acc:.4f}")
    print(classification_report(y_test, pred, target_names=["差评", "好评"], digits=4))
    return vec, model


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    df = load_data()
    print(f"参与训练的数据：{len(df)} 条（正 {int((df.label == 1).sum())}，负 {int((df.label == 0).sum())}）")

    texts = df["剧情简介"].tolist()
    labels = df["label"].tolist()

    build_lexicon(texts, labels, MODELS_DIR / "lexicon.json")
    tfidf, svm = train_svm(texts, labels)
    char_vec, char_lr = train_char_fallback(texts, labels)

    joblib.dump(tfidf, MODELS_DIR / "tfidf.pkl")
    joblib.dump(svm, MODELS_DIR / "svm.pkl")
    joblib.dump(char_vec, MODELS_DIR / "char_tfidf.pkl")
    joblib.dump(char_lr, MODELS_DIR / "char_lr.pkl")
    print("\n模型已保存到 models/ 目录。")
    print("下一步：python analysis_word_freq.py   # 词频统计与词云")
    print("        python main.py                 # 启动六层级情感分析界面")


if __name__ == "__main__":
    main()


