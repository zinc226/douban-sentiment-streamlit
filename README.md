# 豆瓣电影文本数据分析与情感分析（Streamlit Web 应用）

基于附件 `豆瓣电影.xlsx` 构建的文本数据分析 Web 应用：课程「文本分析六步法 + 情感分析 L1-L5 优化路线」的工程化实现。

## 在线访问

部署于 Streamlit Community Cloud：

https://douban-sentiment-streamlit.streamlit.app

## 功能

- **数据概览**：数据规模、字段类型、缺失率、唯一值、前 200 行预览、缺失值 Top15 图
- **词频分析**：jieba 分词、停用词过滤、Top N 高频词、Top20 柱状图、中文词云、CSV/PNG 下载
- **情感分析**：
  - 单条文本：L0 基线、L1 预处理、L2 词典增强、L3 TF-IDF + SVM、L4 融合模型、L5 BERT/回退模型
  - 批量分析：SnowNLP / 词典 / SVM / 融合模型批量打标签，结果可下载 CSV
- **图表分析**：评分分布、类型 Top10、上映年份 Top10、制片国家 Top10、评价人数 Top10
- **模型与说明**：六步法、L0-L5 路线、训练口径、评估指标、局限性与改进方向

## 项目结构

```text
douban-sentiment-streamlit/
├── streamlit_app.py              # Streamlit 入口
├── train_model.py                # 复现模型训练（可选）
├── requirements.txt              # 云端依赖
├── .streamlit/config.toml        # 主题配置
├── layers/                       # L0-L5 分层实现
│   ├── analyzer.py               # 清洗、分词、停用词、BaseAnalyzer
│   ├── l0_baseline.py
│   ├── l1_preprocess.py
│   ├── l2_dict.py
│   ├── l3_svm.py
│   ├── l4_fusion.py
│   └── l5_bert.py
├── models/                       # 已训练模型与词典
├── data/
│   ├── douban_movies.csv.gz      # 由附件豆瓣电影.xlsx抽取的 8 个分析字段（gzip 压缩）
│   ├── samples.json              # 六类演示样例
│   └── stopwords.txt             # 停用词表
└── assets/
    ├── 豆瓣电影词云.png
    └── fonts/simhei.ttf          # 中文字体，供 matplotlib 与词云使用
```

## 本地运行

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 数据说明

原始附件 `豆瓣电影.xlsx` 共 91368 行 × 24 列。为减小云端仓库体积和加快启动速度，Web 应用使用其抽取出的 8 个字段，保存为 `data/douban_movies.csv.gz`：

`电影名称、评分、评价人数、类型、导演、制片国家/地区、上映日期、剧情简介`

字段口径保持不变，支持在侧边栏上传自己的 Excel/CSV 替换默认数据。

## 模型评估

- 有剧情简介记录：65483 条
- 二分类训练数据：9455 条（正面 5004，负面 4451）
- 标签规则：评分 >= 8 为正面，<= 5 为负面，中间评分不参与训练
- TF-IDF(3000) + 线性核 SVM：测试集准确率约 73.66%
- 字符 n-gram 回退模型：约 79.69%

## 说明

- L5 为可插拔 BERT/RoBERTa 层：安装 transformers 并配置模型后可加载真实 RoBERTa；否则自动回退到字符 n-gram 逻辑回归，保证云端应用可运行。
- 当前情感标签由电影评分弱监督构造，存在构念效度与标签噪声问题，详见应用内「模型与说明」页。