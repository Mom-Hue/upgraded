# -*- coding: utf-8 -*-
"""从锁定的分组测试集（test_locked，138 条）中分层抽 20 条做盲测。

只使用 train（339 条）训练盲测用模型，保证这 20 条模型从未见过。
生成：
  盲测20条_人工填写版.xlsx    给组员盲评（无书名、无热度、无标签）
  盲测20条_答案与模型预测.xlsx 真值 + 模型预测，留作对照（勿给盲评人）
"""
import os
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

from features import SynopsisFeatures, clean_text, LABEL_NAMES
from predict import potential_score

warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "..", "..", "数据", "番茄小说600条真实数据.xlsx")
if not os.path.exists(DATA):
    DATA = r"C:/Users/Administrator/Desktop/番茄小说600条真实数据.xlsx"
MANIFEST = os.path.join(BASE, "split_manifest_600.csv")


def main(seed=20261231):
    excel = pd.read_excel(DATA)
    excel["书籍ID"] = excel["书籍ID"].astype(str)
    man = pd.read_csv(MANIFEST, dtype={"书籍ID": str})
    df = excel.merge(man[["书籍ID", "数据集划分"]], on="书籍ID", how="left")
    texts = df["剧情简介"].fillna("").astype(str).map(clean_text).tolist()
    y = df["热度分档(1低-4高)"].map(lambda v: 2 if int(v) == 4 else (1 if int(v) in (2, 3) else 0)).to_numpy()
    split = df["数据集划分"].astype(str).to_numpy()
    tr = np.where(split == "train")[0]
    te = np.where(split == "test_locked")[0]

    rng = np.random.default_rng(seed)
    picked = []
    for k, n_take in [(0, 5), (1, 10), (2, 5)]:
        cand = te[y[te] == k]
        picked.extend(rng.choice(cand, size=n_take, replace=False).tolist())
    picked = sorted(picked)

    feat = SynopsisFeatures(craft_weight=0.05, word_weight=1.0, char_weight=1.0, tag_weight=0.0)
    Xtr = feat.fit_transform([texts[i] for i in tr])
    Xte = feat.transform([texts[i] for i in picked])
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, solver="lbfgs").fit(Xtr, y[tr])
    proba = clf.predict_proba(Xte)
    pred = proba.argmax(1)
    ref = joblib.load(os.path.join(BASE, "model.joblib")).get("ref_proba")
    scores = [potential_score(float(p), ref) if ref is not None else None for p in proba[:, 2]]

    hide, full = [], []
    for n, i in enumerate(picked, 1):
        bid = f"BT{n:02d}"
        hide.append({"编号": bid, "简介正文": df.loc[i, "剧情简介"],
                     "人工盲评档位(不火/中火/大火)": "", "判断依据/备注": ""})
        full.append({"编号": bid, "真实档位": LABEL_NAMES[y[i]], "真实分档(1-4)": int(df.loc[i, "热度分档(1低-4高)"]),
                     "真实阅读量": int(df.loc[i, "阅读量"]),
                     "模型预测档位": LABEL_NAMES[pred[n - 1]], "模型潜力分": scores[n - 1],
                     "原始大火概率": round(float(proba[n - 1, 2]), 4),
                     "预测一致(模型vs真值)": bool(pred[n - 1] == y[i]),
                     "书名(复核用,勿给盲评人)": df.loc[i, "书名"]})

    with pd.ExcelWriter(os.path.join(BASE, "盲测20条_人工填写版.xlsx"), engine="openpyxl") as w:
        pd.DataFrame(hide).to_excel(w, sheet_name="盲评填写", index=False)
        pd.DataFrame({"说明": [
            "请只看简介本身，按「普通番茄免费阅读用户刷到这条简介，30秒内会不会点进去/追读」来判断档位：不火 / 中火 / 大火。",
            "不要查看或搜索书名、热度、阅读量；多位组员请各自独立填写（另存副本分别填，再合并）。",
            "填完发回，我们会揭晓真实档位，统计「模型 vs 真值」「人工 vs 真值」两条线的结果。",
        ]}).to_excel(w, sheet_name="填写说明", index=False)
    with pd.ExcelWriter(os.path.join(BASE, "盲测20条_答案与模型预测.xlsx"), engine="openpyxl") as w:
        pd.DataFrame(full).to_excel(w, sheet_name="真值与模型预测", index=False)
    print("抽样来源: test_locked(138条) | 真值分布:",
          pd.Series([LABEL_NAMES[y[i]] for i in picked]).value_counts().to_dict())
    print("模型(仅train训练)在20条盲测上的准确率:", round(float((pred == y[picked]).mean()), 3))


if __name__ == "__main__":
    main()
