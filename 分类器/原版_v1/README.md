# 分类器原版 v1（初版，保留作对照）

这是项目最初交付的分类器版本，从本仓库历史提交 `07d3851` 原样恢复，用于和改进版 v2 对照。

## 特点

- 三分类标签：`小火 / 中火 / 大火`（热度分档 1 / 2–3 / 4）
- 输出方式：直接给出模型校准后的三档概率，例如「大火 34% / 中火 32% / 小火 27%」
- 特征与模型：jieba 分词 + 词级/字级 TF-IDF + 71 项写作手法特征，L2 正则逻辑回归（`balanced`）
- 交互：命令行 `predict.py` 与本地网页 `web.py` / `index.html`

## 运行

```bash
pip install -r requirements.txt
python train.py               # 生成 model.joblib
python predict.py "粘贴简介"
python web.py                 # http://127.0.0.1:8765
```

> 本版不含 `model.joblib`，运行 `train.py` 即可重新生成。原版暴露的问题（标签用词、概率过于保守、缺少明确改稿建议）及改进思路，见仓库根目录 `改进报告.md`。
