# -*- coding: utf-8 -*-
"""豆瓣电影文本数据分析与情感分析 Streamlit Web 应用。
运行：streamlit run streamlit_app.py
"""
from __future__ import annotations

import io
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import jieba
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import streamlit as st
from wordcloud import WordCloud

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from layers import create_all_analyzers, clean_text  # noqa: E402
from layers.l0_baseline import L0Baseline  # noqa: E402
from layers.l2_dict import L2Dictionary  # noqa: E402
from layers.l3_svm import L3SVM  # noqa: E402
from layers.l4_fusion import L4Fusion  # noqa: E402

DATA_PATH = ROOT / "data" / "douban_movies.csv.gz"
SAMPLES_PATH = ROOT / "data" / "samples.json"
STOPWORDS_PATH = ROOT / "data" / "stopwords.txt"
FONT_PATH = ROOT / "assets" / "fonts" / "simhei.ttf"

# 注册中文字体，保证 matplotlib 和词云都能正常显示中文
if FONT_PATH.exists():
    try:
        font_manager.fontManager.addfont(str(FONT_PATH))
        matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass

st.set_page_config(
    page_title="豆瓣电影文本数据分析与情感分析",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.main { background: #f7f9fc; }
.hero {
    background: linear-gradient(120deg, #162447 0%, #1f4068 55%, #1b6ca8 100%);
    padding: 28px 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 18px;
    box-shadow: 0 8px 24px rgba(22, 36, 71, 0.18);
}
.hero-title { font-size: 34px; font-weight: 800; letter-spacing: 1px; margin-bottom: 8px; }
.hero-sub { font-size: 16px; opacity: 0.9; line-height: 1.7; }
.hero-tags { margin-top: 12px; }
.tag {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 13px;
    margin-right: 8px;
    margin-bottom: 4px;
}
.card {
    background: white;
    border: 1px solid #e6ebf2;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 2px 8px rgba(30, 50, 90, 0.04);
}
.section-title { font-size: 24px; font-weight: 800; color: #162447; margin: 4px 0 14px 0; }
.small-muted { color: #6b7a90; font-size: 13px; }
.result-note {
    background: #eef6ff;
    border-left: 4px solid #1b6ca8;
    padding: 12px 16px;
    border-radius: 8px;
    color: #24415f;
    margin: 10px 0;
}
[data-testid="stMetricValue"] { font-size: 26px; font-weight: 800; color: #162447; }
[data-testid="stMetricLabel"] { font-size: 14px; color: #52657a; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: #eef3f9;
    border-radius: 10px 10px 0 0;
    padding: 8px 18px;
}
.stTabs [aria-selected="true"] {
    background: #ffffff;
    color: #1b6ca8;
    font-weight: 700;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------- 数据与模型缓存 ----------------
@st.cache_data(show_spinner=False)
def load_default_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        st.error(f"找不到数据文件：{DATA_PATH}")
        return pd.DataFrame()
    return pd.read_csv(DATA_PATH, compression="gzip")


@st.cache_data(show_spinner=False)
def load_uploaded_data(file_bytes: bytes, filename: str) -> pd.DataFrame:
    bio = io.BytesIO(file_bytes)
    name = filename.lower()
    if name.endswith(".csv"):
        for enc in ("utf-8-sig", "gbk", "gb18030", "utf-8"):
            try:
                bio.seek(0)
                return pd.read_csv(bio, encoding=enc)
            except Exception:
                continue
        bio.seek(0)
        return pd.read_csv(bio)
    xls = pd.ExcelFile(bio)
    sheet = xls.sheet_names[0] if xls.sheet_names else None
    return xls.parse(sheet_name=sheet)


@st.cache_data(show_spinner=False)
def get_stopwords() -> tuple[str, ...]:
    if STOPWORDS_PATH.exists():
        return tuple(STOPWORDS_PATH.read_text(encoding="utf-8").split())
    return tuple()


@st.cache_data(show_spinner=False)
def get_samples() -> dict:
    if SAMPLES_PATH.exists():
        return json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    return {}


@st.cache_resource(show_spinner=False)
def get_analyzers():
    return create_all_analyzers()


def get_text_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
            if df[c].astype(str).str.len().mean() > 3:
                cols.append(str(c))
    return cols or [str(c) for c in df.columns]


# ---------------- 词频与词云工具 ----------------
@st.cache_data(show_spinner=False)
def word_frequency(texts: tuple[str, ...], stopwords: tuple[str, ...], top_n: int):
    counter: Counter = Counter()
    stop = set(stopwords)
    for text in texts:
        clean = clean_text(text, keep_space=True)
        for w in jieba.lcut(clean):
            w = w.strip()
            if len(w) < 2 or w in stop or w.isdigit():
                continue
            counter[w] += 1
    total = sum(counter.values()) or 1
    top = counter.most_common(top_n)
    df_words = pd.DataFrame(
        [(i, w, c, c / total) for i, (w, c) in enumerate(top, 1)],
        columns=["排名", "词语", "出现次数", "占比"],
    )
    return df_words, counter


def make_wordcloud_image(counter: Counter) -> bytes:
    font = str(FONT_PATH) if FONT_PATH.exists() else None
    wc = WordCloud(
        font_path=font,
        width=1300,
        height=650,
        background_color="white",
        max_words=220,
        colormap="viridis",
        prefer_horizontal=0.9,
    ).generate_from_frequencies(dict(counter))
    img = wc.to_image()
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def plot_top_words(df_words: pd.DataFrame, n: int = 20) -> plt.Figure:
    data = df_words.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=110)
    bars = ax.barh(data["词语"], data["出现次数"], color="#3b82c4")
    ax.set_title(f"Top {n} 高频词", fontsize=15, fontweight="bold", color="#162447")
    ax.set_xlabel("出现次数")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.bar_label(bars, padding=3, fontsize=8, color="#334155")
    fig.tight_layout()
    return fig


def fig_to_png(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    return buf.getvalue()


def score_to_color(label: str) -> str:
    return {"正面": "#16a34a", "负面": "#dc2626", "中性": "#d97706"}.get(label, "#64748b")


def sentiment_label(score: float) -> str:
    if score >= 0.55:
        return "正面"
    if score <= 0.45:
        return "负面"
    return "中性"


# ---------------- 侧边栏与数据加载 ----------------
st.sidebar.markdown("## 🎬 文本分析工作台")
st.sidebar.caption("Python 与数据处理基础 · 文本数据分析")

uploaded = st.sidebar.file_uploader(
    "上传自己的 Excel / CSV（可选）",
    type=["xlsx", "xls", "csv"],
    help="不上传时默认使用附件中的豆瓣电影数据（已转为压缩 CSV 以加快云端加载）。",
)

default_df = load_default_data()
df = default_df
data_source = "豆瓣电影.xlsx（预处理版）"

if uploaded is not None:
    try:
        with st.spinner("正在读取上传文件..."):
            df = load_uploaded_data(uploaded.getvalue(), uploaded.name)
        data_source = f"上传文件：{uploaded.name}"
    except Exception as exc:
        st.sidebar.error(f"文件读取失败：{exc}")
        df = default_df

if df is None or df.empty:
    st.error("没有可分析的数据。请检查数据文件是否为空。")
    st.stop()

st.sidebar.success(f"当前数据：{data_source}")
st.sidebar.metric("数据规模", f"{df.shape[0]:,} 行 × {df.shape[1]} 列")
st.sidebar.caption(f"缺失单元格：{int(df.isna().sum().sum()):,} ｜ 重复行：{int(df.duplicated().sum()):,}")

st.sidebar.divider()
page = st.sidebar.radio(
    "功能导航",
    ["📊 数据概览", "🔤 词频分析", "💬 情感分析", "📈 图表分析", "📘 模型与说明"],
)
st.sidebar.divider()
st.sidebar.markdown(
    "**分析路线**\n\n"
    "数据读取 → 清洗 → 分词 → 停用词过滤 → 词频统计 → 词云 → L0-L5 情感对比 → 可视化"
)
st.sidebar.caption("部署：Streamlit Community Cloud")

st.markdown(
    """
<div class="hero">
  <div class="hero-title">豆瓣电影文本数据分析与情感分析</div>
  <div class="hero-sub">从中文分词、词频统计、词云，到 L0-L5 多层级情感分析与可视化，一站式完成文本数据探索。</div>
  <div class="hero-tags">
    <span class="tag">pandas</span><span class="tag">jieba</span><span class="tag">SnowNLP</span>
    <span class="tag">TF-IDF + SVM</span><span class="tag">WordCloud</span><span class="tag">Streamlit</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

text_cols = get_text_columns(df)
default_text_col = "剧情简介" if "剧情简介" in df.columns else text_cols[0]
stopwords_base = get_stopwords()
samples = get_samples()


# ==================== 页面 1：数据概览 ====================
if page == "📊 数据概览":
    st.markdown('<div class="section-title">📊 数据概览</div>', unsafe_allow_html=True)

    rated_count = int((df["评分"] > 0).sum()) if "评分" in df.columns else 0
    plot_count = int(df["剧情简介"].notna().sum()) if "剧情简介" in df.columns else 0
    missing_cells = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("数据行数", f"{len(df):,}")
    m2.metric("字段数量", f"{df.shape[1]}")
    m3.metric("有效评分电影", f"{rated_count:,}" if rated_count else "—")
    m4.metric("有剧情简介", f"{plot_count:,}" if plot_count else "—")
    m5.metric("缺失单元格", f"{missing_cells:,}")

    st.markdown(
        f"""
<div class="result-note">
当前数据来源：<b>{data_source}</b>。数据共 <b>{len(df):,}</b> 行、<b>{df.shape[1]}</b> 列；
其中评分大于 0 的记录 <b>{rated_count:,}</b> 条，包含剧情简介的记录 <b>{plot_count:,}</b> 条，重复行 <b>{dup_rows}</b> 条。
</div>
""",
        unsafe_allow_html=True,
    )

    tab_info, tab_preview, tab_missing = st.tabs(["字段信息", "数据预览", "缺失值分析"])

    with tab_info:
        info_rows = []
        for col in df.columns:
            s = df[col]
            miss = int(s.isna().sum())
            info_rows.append(
                {
                    "列名": str(col),
                    "类型": str(s.dtype),
                    "非空数": int(s.notna().sum()),
                    "缺失数": miss,
                    "缺失率": f"{miss / len(df) * 100:.2f}%",
                    "唯一值数": int(s.nunique(dropna=True)),
                }
            )
        info_df = pd.DataFrame(info_rows)
        st.dataframe(info_df, width="stretch", height=420, hide_index=True)
        st.download_button(
            "下载字段信息 CSV",
            data=info_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="字段信息.csv",
            mime="text/csv",
        )

    with tab_preview:
        st.caption("默认展示前 200 行，可通过表格右上角搜索或滚动查看。")
        st.dataframe(df.head(200), width="stretch", height=520)

    with tab_missing:
        miss_series = df.isna().mean().sort_values(ascending=False)
        miss_series = miss_series[miss_series > 0]
        if miss_series.empty:
            st.success("当前数据没有缺失值。")
        else:
            top_miss = miss_series.head(15).iloc[::-1]
            fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=110)
            bars = ax.barh(top_miss.index.astype(str), top_miss.values * 100, color="#e07a5f")
            ax.set_title("各字段缺失率 Top15（%）", fontsize=14, fontweight="bold", color="#162447")
            ax.set_xlabel("缺失率（%）")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="x", alpha=0.25)
            ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        if "评分" in df.columns:
            zero_rating = int((df["评分"] == 0).sum())
            st.info(f"评分列中有 {zero_rating:,} 条记录的值为 0，这些通常是未评分数据，分析时应先过滤为 评分 > 0。")


# ==================== 页面 2：词频分析 ====================
elif page == "🔤 词频分析":
    st.markdown('<div class="section-title">🔤 词频统计与词云</div>', unsafe_allow_html=True)
    st.caption("流程：选择文本列 → jieba 分词 → 停用词/单字/数字过滤 → Counter 词频统计 → 柱状图与词云。")

    c1, c2, c3 = st.columns([2.0, 1.0, 1.3])
    with c1:
        selected_col = st.selectbox("文本列", text_cols, index=text_cols.index(default_text_col))
    with c2:
        top_n = st.slider("Top N", min_value=10, max_value=100, value=50, step=10)
    with c3:
        max_records = st.number_input(
            "参与统计的文本条数（0=全部）",
            min_value=0,
            max_value=int(len(df)),
            value=int(min(20000, len(df))),
            step=5000,
            help="豆瓣数据有 6 万多条有效简介，全部统计需要十几秒；演示时可用 20000 条。",
        )

    with st.expander("停用词设置（可选）", expanded=False):
        st.caption(f"已加载内置停用词 {len(stopwords_base)} 个。下面可以追加额外停用词，用空格或换行分隔。")
        extra_stop_text = st.text_area(
            "额外停用词",
            value="",
            height=90,
            placeholder="例如：电影 影片 讲述 故事 由于 于是",
            label_visibility="collapsed",
        )

    run_words = st.button("开始词频统计", type="primary", width="content")

    extra_words = [w.strip() for w in re.split(r"[\s,，、;；]+", extra_stop_text) if w.strip()]
    word_key = f"{data_source}|{selected_col}|{max_records}|{top_n}|{' '.join(extra_words)}"

    if run_words:
        series = df[selected_col].dropna().astype(str).str.strip()
        series = series[series != ""]
        if max_records and max_records > 0:
            series = series.head(int(max_records))
        if series.empty:
            st.warning("该列没有可用文本。")
        else:
            with st.spinner(f"正在对 {len(series):,} 条文本进行分词与词频统计，请稍候..."):
                stop_tuple = tuple(set(stopwords_base) | set(extra_words))
                df_words, counter = word_frequency(tuple(series.tolist()), stop_tuple, int(top_n))
                wc_bytes = make_wordcloud_image(counter)
                st.session_state["word_result"] = {
                    "key": word_key,
                    "df": df_words,
                    "counter": counter,
                    "sample_n": len(series),
                    "wc_bytes": wc_bytes,
                    "col": selected_col,
                }

    result = st.session_state.get("word_result")
    if result and result.get("key") == word_key:
        df_words = result["df"]
        counter = result["counter"]
        sample_n = result["sample_n"]
        st.markdown(
            f"""
<div class="result-note">
已完成统计：参与文本 <b>{sample_n:,}</b> 条，共得到 <b>{len(counter):,}</b> 个有效词语，
总词次 <b>{sum(counter.values()):,}</b>。下表中占比 = 该词出现次数 / 全部有效词次。
</div>
""",
            unsafe_allow_html=True,
        )

        left, right = st.columns([1.05, 1.0])
        with left:
            fig = plot_top_words(df_words, n=min(20, len(df_words)))
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        with right:
            st.markdown("##### 中文词云")
            st.image(result["wc_bytes"], width="stretch")
            st.caption("词云面积编码频率，适合直观展示；精确比较请参考左侧柱状图和下方表格。")

        st.markdown("##### 高频词明细")
        show_df = df_words.copy()
        show_df["占比"] = (show_df["占比"] * 100).round(2).astype(str) + "%"
        st.dataframe(show_df, width="stretch", height=360, hide_index=True)

        d1, d2 = st.columns(2)
        with d1:
            csv_bytes = df_words.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "下载词频统计 CSV",
                data=csv_bytes,
                file_name=f"词频统计_{result['col']}.csv",
                mime="text/csv",
                width="stretch",
            )
        with d2:
            st.download_button(
                "下载词云 PNG",
                data=result["wc_bytes"],
                file_name="豆瓣电影词云.png",
                mime="image/png",
                width="stretch",
            )
    else:
        st.info("设置好文本列、Top N 和参与统计条数后，点击「开始词频统计」。")
        if "剧情简介" in df.columns:
            st.caption("示例：默认对 20000 条剧情简介做分词统计，首次运行约需几秒。")


# ==================== 页面 3：情感分析 ====================
elif page == "💬 情感分析":
    st.markdown('<div class="section-title">💬 多层级情感分析</div>', unsafe_allow_html=True)
    st.caption("对比 L0 基线、L1 预处理、L2 词典增强、L3 TF-IDF+SVM、L4 融合模型、L5 BERT/回退模型。")

    analyzers = get_analyzers()

    def run_single_analysis(text: str):
        rows = []
        evidence = []
        for analyzer in analyzers:
            r = analyzer.analyze(text)
            rows.append(
                {
                    "层级": r["level"],
                    "名称": r["name"],
                    "正面得分": round(float(r["score"]), 4),
                    "判定": r["label"],
                    "耗时": r["耗时"],
                    "状态": r["status"],
                }
            )
            evidence.append(
                {
                    "层级": r["level"],
                    "名称": r["name"],
                    "得分": round(float(r["score"]), 4),
                    "判定": r["label"],
                    "状态": r["status"],
                    "依据": r.get("evidence", ""),
                }
            )
        return pd.DataFrame(rows), evidence

    def plot_layer_scores(df_res: pd.DataFrame) -> plt.Figure:
        data = df_res.iloc[::-1]
        colors = [score_to_color(x) for x in data["判定"]]
        fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=110)
        bars = ax.barh(data["层级"] + " " + data["名称"], data["正面得分"], color=colors, alpha=0.9)
        ax.set_xlim(0, 1)
        ax.set_xlabel("正面概率 / 得分（0=负面，1=正面）")
        ax.set_title("L0-L5 各层得分对比", fontsize=14, fontweight="bold", color="#162447")
        ax.axvline(0.5, color="#94a3b8", linestyle="--", linewidth=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        fig.tight_layout()
        return fig

    tab_single, tab_batch = st.tabs(["单条文本分析", "批量情感分析"])

    with tab_single:
        sample_names = list(samples.keys())
        default_idx = sample_names.index("电影差评") if "电影差评" in sample_names else 0
        sample_name = st.selectbox("快速选择示例文本", sample_names, index=default_idx)
        default_text = samples.get(
            sample_name,
            "节奏拖沓，看到一半就想离场。剧本逻辑漏洞太多，完全浪费了这么好的卡司。",
        )
        input_text = st.text_area(
            "输入一段影评、游戏评论或任意中文文本",
            value=default_text,
            height=130,
            key=f"single_input_{sample_name}",
        )
        col_a, col_b = st.columns([1, 5])
        with col_a:
            do_single = st.button("开始六层分析", type="primary", width="stretch")

        if do_single and input_text.strip():
            with st.spinner("正在运行 L0-L5 六个层级..."):
                df_res, evidence = run_single_analysis(input_text.strip())
                st.session_state["single_payload"] = {
                    "text": input_text.strip(),
                    "df": df_res,
                    "evidence": evidence,
                }

        # 首次进入页面时自动分析默认示例，方便直接查看结果
        if "single_payload" not in st.session_state and input_text.strip():
            with st.spinner("正在初始化示例分析..."):
                df_res, evidence = run_single_analysis(input_text.strip())
                st.session_state["single_payload"] = {
                    "text": input_text.strip(),
                    "df": df_res,
                    "evidence": evidence,
                }

        payload = st.session_state.get("single_payload")
        if payload:
            df_res = payload["df"]
            evidence = payload["evidence"]
            row_l2 = df_res.loc[df_res["层级"] == "L2", "正面得分"].iloc[0] if (df_res["层级"] == "L2").any() else 0.5
            row_l4 = df_res.loc[df_res["层级"] == "L4", "正面得分"].iloc[0] if (df_res["层级"] == "L4").any() else 0.5
            row_l5 = df_res.loc[df_res["层级"] == "L5", "正面得分"].iloc[0] if (df_res["层级"] == "L5").any() else 0.5

            sm1, sm2, sm3, sm4 = st.columns(4)
            sm1.metric("文本长度", f"{len(payload['text'])} 字")
            sm2.metric("L2 词典判定", sentiment_label(float(row_l2)))
            sm3.metric("L4 融合得分", f"{float(row_l4):.3f}")
            sm4.metric("L5 BERT/回退得分", f"{float(row_l5):.3f}")

            st.markdown("##### 六层得分表")
            show_res = df_res.copy()
            show_res["正面得分"] = show_res["正面得分"].map(lambda x: f"{x:.4f}")
            st.dataframe(show_res, width="stretch", hide_index=True)

            st.markdown("##### 得分可视化")
            fig = plot_layer_scores(df_res)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            st.markdown("##### 判断依据（证据面板）")
            for item in evidence:
                title = f"{item['层级']} · {item['名称']} ｜ 得分 {item['得分']:.4f} ｜ 判定：{item['判定']} ｜ {item['状态']}"
                with st.expander(title, expanded=item["层级"] in ("L2", "L4", "L5")):
                    st.write(item["依据"])

            st.markdown(
                """
<div class="result-note">
说明：L0/L1 使用 SnowNLP，容易出现领域不匹配；L2 引入正负情感词典；L3 使用豆瓣高分/低分电影简介训练；
L4 为加权融合；L5 在未安装 transformers 时自动使用字符 n-gram 回退模型。误判本身正是多层对比要分析的对象。
</div>
""",
                unsafe_allow_html=True,
            )


    with tab_batch:
        st.caption("批量分析适合对一批文本快速打标签。为保证云端响应速度，默认最多处理 200 条。")
        b1, b2, b3 = st.columns([2.0, 1.2, 1.3])
        with b1:
            batch_col = st.selectbox("批量文本列", text_cols, index=text_cols.index(default_text_col), key="batch_col")
        with b2:
            batch_method = st.selectbox(
                "情感分析方法",
                ["SnowNLP 基线", "词典增强", "SVM 模型", "融合模型"],
                index=3,
                key="batch_method",
            )
        with b3:
            batch_max = st.number_input(
                "最多处理条数",
                min_value=10,
                max_value=int(len(df)),
                value=int(min(200, len(df))),
                step=50,
                key="batch_max",
            )

        do_batch = st.button("开始批量分析", type="primary", key="run_batch")
        if do_batch:
            series = df[batch_col].dropna().astype(str).str.strip()
            series = series[series != ""].head(int(batch_max))
            if series.empty:
                st.warning("该列没有可用文本。")
            else:
                method_map = {
                    "SnowNLP 基线": L0Baseline,
                    "词典增强": L2Dictionary,
                    "SVM 模型": L3SVM,
                    "融合模型": L4Fusion,
                }
                with st.spinner(f"正在加载 {batch_method} 分析器..."):
                    analyzer = method_map[batch_method]()
                progress = st.progress(0)
                status = st.empty()
                results = []
                t0 = time.perf_counter()
                for i, text in enumerate(series.tolist(), 1):
                    r = analyzer.analyze(text)
                    results.append(
                        {
                            "序号": i,
                            "文本": text[:240] + ("..." if len(text) > 240 else ""),
                            "正面得分": round(float(r["score"]), 4),
                            "判定": r["label"],
                        }
                    )
                    if i % 10 == 0 or i == len(series):
                        progress.progress(i / len(series))
                        status.caption(f"已完成 {i}/{len(series)} 条...")
                elapsed = time.perf_counter() - t0
                progress.empty()
                status.empty()
                st.session_state["batch_payload"] = {
                    "df": pd.DataFrame(results),
                    "method": batch_method,
                    "elapsed": elapsed,
                    "col": batch_col,
                }

        batch_payload = st.session_state.get("batch_payload")
        if batch_payload:
            bdf = batch_payload["df"]
            counts = bdf["判定"].value_counts().to_dict()
            bm1, bm2, bm3, bm4 = st.columns(4)
            bm1.metric("已分析条数", f"{len(bdf):,}")
            bm2.metric("正面", f"{counts.get('正面', 0):,}")
            bm3.metric("负面", f"{counts.get('负面', 0):,}")
            bm4.metric("中性", f"{counts.get('中性', 0):,}")
            st.caption(
                f"方法：{batch_payload['method']} ｜ 文本列：{batch_payload['col']} ｜ 耗时：{batch_payload['elapsed']:.2f} 秒"
            )
            st.dataframe(bdf, width="stretch", height=420, hide_index=True)
            st.download_button(
                "下载批量分析结果 CSV",
                data=bdf.to_csv(index=False).encode("utf-8-sig"),
                file_name="批量情感分析结果.csv",
                mime="text/csv",
            )
            st.info("批量模式未包含 L5（BERT/回退模型），因为逐条推理较慢；单条分析页可以查看完整 L0-L5 对比。")
        else:
            st.info("选择文本列、方法和处理条数后，点击「开始批量分析」。")


# ==================== 页面 4：图表分析 ====================
elif page == "📈 图表分析":
    st.markdown('<div class="section-title">📈 数据可视化</div>', unsafe_allow_html=True)

    chart_types = ["评分分布", "类型 Top10", "上映年份 Top10", "制片国家 Top10", "评价人数 Top10"]
    cc1, cc2 = st.columns([2, 1])
    with cc1:
        chart_type = st.selectbox("图表类型", chart_types)
    with cc2:
        chart_topn = st.slider("Top N", min_value=5, max_value=30, value=10, step=5)

    required = {
        "评分分布": ["评分"],
        "类型 Top10": ["类型"],
        "上映年份 Top10": ["上映日期"],
        "制片国家 Top10": ["制片国家/地区"],
        "评价人数 Top10": ["电影名称", "评价人数"],
    }
    missing_cols = [c for c in required[chart_type] if c not in df.columns]

    if missing_cols:
        st.warning(f"当前数据缺少列：{', '.join(missing_cols)}，无法绘制「{chart_type}」。")
    else:
        fig = None
        insight = ""
        try:
            if chart_type == "评分分布":
                data = df.loc[df["评分"] > 0, "评分"].dropna()
                counts = data.value_counts().sort_index()
                fig, ax = plt.subplots(figsize=(10, 5.2), dpi=110)
                bars = ax.bar(counts.index.astype(str), counts.values, color="#2563eb")
                ax.set_title("评分分布（评分 > 0）", fontsize=15, fontweight="bold", color="#162447")
                ax.set_xlabel("评分")
                ax.set_ylabel("电影数量")
                ax.tick_params(axis="x", rotation=45, labelsize=8)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.grid(axis="y", alpha=0.25)
                insight = f"有效评分样本 {len(data):,} 部，平均评分 {data.mean():.2f}，中位数 {data.median():.2f}。"
            elif chart_type == "类型 Top10":
                counter = Counter()
                for s in df["类型"].dropna().astype(str):
                    for t in s.split("/"):
                        t = t.strip()
                        if t:
                            counter[t] += 1
                top = counter.most_common(chart_topn)
                fig, ax = plt.subplots(figsize=(10, 5.2), dpi=110)
                bars = ax.barh([x[0] for x in top][::-1], [x[1] for x in top][::-1], color="#f59e0b")
                ax.set_title(f"电影类型 Top{chart_topn}", fontsize=15, fontweight="bold", color="#162447")
                ax.set_xlabel("电影数量")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.grid(axis="x", alpha=0.25)
                ax.bar_label(bars, padding=3, fontsize=8)
                insight = f"共统计到 {len(counter)} 种类型，出现最多的是「{top[0][0]}」（{top[0][1]:,} 次）。" if top else ""
            elif chart_type == "上映年份 Top10":
                years = df["上映日期"].dropna().astype(str).str.extract(r"((?:19|20)\d{2})")[0].dropna()
                top = years.value_counts().head(chart_topn).sort_index()
                fig, ax = plt.subplots(figsize=(10, 5.2), dpi=110)
                bars = ax.bar(top.index.astype(str), top.values, color="#16a34a")
                ax.set_title(f"上映年份 Top{chart_topn}", fontsize=15, fontweight="bold", color="#162447")
                ax.set_xlabel("年份")
                ax.set_ylabel("电影数量")
                ax.tick_params(axis="x", rotation=45, labelsize=8)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.grid(axis="y", alpha=0.25)
                insight = f"上映年份提取自「上映日期」字段，共解析出 {len(years):,} 条年份记录。"
            elif chart_type == "制片国家 Top10":
                counter = Counter()
                for s in df["制片国家/地区"].dropna().astype(str):
                    for c in re.split(r"[/、,，]", s):
                        c = c.strip()
                        if c:
                            counter[c] += 1
                top = counter.most_common(chart_topn)
                fig, ax = plt.subplots(figsize=(10, 5.2), dpi=110)
                bars = ax.barh([x[0] for x in top][::-1], [x[1] for x in top][::-1], color="#dc2626")
                ax.set_title(f"制片国家/地区 Top{chart_topn}", fontsize=15, fontweight="bold", color="#162447")
                ax.set_xlabel("电影数量")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.grid(axis="x", alpha=0.25)
                ax.bar_label(bars, padding=3, fontsize=8)
                insight = f"共统计到 {len(counter)} 个国家/地区，排名第一的是「{top[0][0]}」（{top[0][1]:,} 次）。" if top else ""
            elif chart_type == "评价人数 Top10":
                data = df[["电影名称", "评价人数"]].dropna().sort_values("评价人数", ascending=False).head(chart_topn)
                fig, ax = plt.subplots(figsize=(10, 5.2), dpi=110)
                names = [str(x)[:30] + ("..." if len(str(x)) > 30 else "") for x in data["电影名称"][::-1]]
                bars = ax.barh(names, data["评价人数"][::-1], color="#7c3aed")
                ax.set_title(f"评价人数 Top{chart_topn}", fontsize=15, fontweight="bold", color="#162447")
                ax.set_xlabel("评价人数")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.grid(axis="x", alpha=0.25)
                ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=8)
                insight = f"评价人数最高的是《{data.iloc[0]['电影名称']}》，共 {int(data.iloc[0]['评价人数']):,} 人评价。"
            if fig is not None:
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                if insight:
                    st.markdown(f'<div class="result-note">{insight}</div>', unsafe_allow_html=True)
                st.download_button(
                    "下载当前图表 PNG",
                    data=fig_to_png(fig),
                    file_name=f"{chart_type}.png",
                    mime="image/png",
                )
                plt.close(fig)
        except Exception as exc:
            st.error(f"绘图失败：{exc}")


# ==================== 页面 5：模型与说明 ====================
elif page == "📘 模型与说明":
    st.markdown('<div class="section-title">📘 模型说明与实验设计</div>', unsafe_allow_html=True)

    st.markdown("#### 一、文本分析六步法")
    st.markdown(
        """
<div class="card">
<b>① 读取</b>：pandas 读取豆瓣电影数据 → <b>② 清洗</b>：正则去除 URL、HTML、标点和特殊符号 →
<b>③ 分词</b>：jieba 精确模式 → <b>④ 过滤</b>：去除停用词、单字和纯数字 →
<b>⑤ 统计</b>：Counter 统计词频 → <b>⑥ 进阶</b>：词云、TF-IDF、L0-L5 情感分析、可视化。
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("#### 二、L0-L5 多层级情感分析")
    layer_rows = [
        ("L0", "基线", "SnowNLP 直接打分，不做预处理", "对照组"),
        ("L1", "预处理优化", "去 URL/HTML/标点/数字后再用 SnowNLP", "验证清洗是否有效"),
        ("L2", "词典增强", "正负情感词典 + 领域特征词命中计数", "引入先验知识"),
        ("L3", "模型微调", "TF-IDF(3000) + 线性核 SVM", "监督学习"),
        ("L4", "融合模型", "SnowNLP 0.35 + 词典 0.20 + SVM 0.45", "集成学习"),
        ("L5", "BERT", "RoBERTa 管道；不可用时字符 n-gram 逻辑回归回退", "上下文语义"),
    ]
    st.dataframe(
        pd.DataFrame(layer_rows, columns=["层级", "名称", "做法", "作用"]),
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### 三、模型训练与数据口径")
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("原始电影记录", "91,368")
    t2.metric("有剧情简介", "65,483")
    t3.metric("二分类训练集", "9,455")
    t4.metric("正 / 负样本", "5,004 / 4,451")
    st.markdown(
        """
<div class="card">
<b>标签规则</b>：评分为 0 视为未评分并过滤；评分 ≥ 8 记为正面，评分 ≤ 5 记为负面，中间评分不参与二分类训练。<br>
<b>向量化</b>：先 jieba 分词，再用 TF-IDF 提取 3000 维特征（词模式，token_pattern 使用空白切分，避免 lambda 无法序列化）。<br>
<b>分类器</b>：线性核 SVM，<code>class_weight='balanced'</code>，输出正面概率。<br>
<b>评估结果</b>：TF-IDF + 线性核 SVM 测试集准确率约 <b>73.66%</b>；字符 n-gram 回退模型约 <b>79.69%</b>。
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("#### 四、可视化与分析原则")
    st.markdown(
        """
- <b>词频统计</b>是描述性分析：高频词反映语料主题，但受分词词典、停用词表影响。
- <b>TF-IDF</b>同时考虑词在当前文本的频率和在整个语料中的稀有度，降低烂大街词的权重。
- <b>词云</b>面积编码频率，适合展示；精确比较应看柱状图和词频表。
- <b>L0-L5 对比</b>是探索性消融：观察预处理、词典、监督模型、融合模型和预训练模型各自的作用。
- <b>评分分布</b>看集中趋势与长尾；<b>类型/国家 TopN</b>看类别频率；<b>评价人数</b>通常呈长尾分布。
""",
        unsafe_allow_html=True,
    )

    st.markdown("#### 五、局限性与改进方向")
    st.markdown(
        """
<div class="card">
<b>1. 构念效度</b>：用电影评分作为文本情感标签是弱监督代理，评分是观众对电影的整体评价，不等于剧情简介的情感。<br>
<b>2. 标签噪声</b>：高分电影简介不一定正面，低分电影简介也不一定负面。<br>
<b>3. 样本偏差</b>：数据仅覆盖豆瓣电影，且有简介、有评分的子集不能代表全部中文文本。<br>
<b>4. 模型局限</b>：SnowNLP 领域不匹配；词袋模型丢失词序，难以处理否定与反语；L4 当前是决策级融合，权重为经验设定。<br>
<b>5. 改进方向</b>：采集真实影评短评并人工标注；加入否定词处理；做特征级融合；用验证集学习融合权重；微调 RoBERTa；按电影/时间做分组划分，避免相似样本泄漏。
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("#### 六、课程对应关系")
    st.caption("本应用对应课程「文本数据分析」第二部分（六步法、词频、词云）与第三部分（L1-L5 情感优化路线），同时结合表格数据处理与可视化模块。")

st.markdown("---")
st.caption("Python 与数据处理基础 · 文本数据分析 Streamlit Web 应用 ｜ 数据来源：豆瓣电影.xlsx（附件预处理版）")

