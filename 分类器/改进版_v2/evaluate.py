# -*- coding: utf-8 -*-
"""正式评测脚本（采用数据分析组产出的 split_manifest_600.csv 切分）。

主任务：三分类（不火 / 中火 / 大火），仅用「剧情简介」文本。
切分口径：按作者分组（同一作者作品不跨集），train 339 / dev 123 / test_locked 138，
          test_locked 仅在最终方案锁定后评估一次。
对照：同一特征与模型配置下，附「高阅读量（阅读量>=10万，二分类）」结果用于参考。

输出：
  eval_results.json            机器可读的全量指标
  predictions_test_locked.csv  锁定测试集逐条预测（含模型原始概率，供结果表使用）
"""
import json
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score)

from features import SynopsisFeatures, LABEL_NAMES, clean_text

warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "..", "..", "数据", "番茄小说600条真实数据.xlsx")
if not os.path.exists(DATA):
    DATA = r"C:/Users/Administrator/Desktop/番茄小说600条真实数据.xlsx"
MANIFEST = os.path.join(BASE, "split_manifest_600.csv")
CFG = dict(craft_weight=0.05, word_weight=1.0, char_weight=1.0, tag_weight=0.0, C=0.1, class_weight="balanced")


def metrics(y_true, y_pred):
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "recall": {LABEL_NAMES[k]: round(float(recall_score(y_true, y_pred, labels=[k], average="macro")), 4)
                   for k in [0, 1, 2]},
        "n": int(len(y_true)),
    }


def fit_model(texts, y, tr_idx):
    feat = SynopsisFeatures(craft_weight=CFG["craft_weight"], word_weight=CFG["word_weight"],
                            char_weight=CFG["char_weight"], tag_weight=CFG["tag_weight"])
    X_tr = feat.fit_transform([texts[i] for i in tr_idx])
    clf = LogisticRegression(C=CFG["C"], class_weight=CFG["class_weight"], max_iter=2000, solver="lbfgs")
    clf.fit(X_tr, y[tr_idx])
    return feat, clf


def main():
    excel = pd.read_excel(DATA)
    excel["书籍ID"] = excel["书籍ID"].astype(str)
    man = pd.read_csv(MANIFEST, dtype={"书籍ID": str})
    df = excel.merge(man[["书籍ID", "主分类", "数据集划分", "锁定状态", "统一标签"]], on="书籍ID", how="left")
    assert df["数据集划分"].notna().all(), "存在未匹配到切分清单的样本"

    texts = df["剧情简介"].fillna("").astype(str).map(clean_text).tolist()
    y3 = df["热度分档(1低-4高)"].map(lambda v: 2 if int(v) == 4 else (1 if int(v) in (2, 3) else 0)).to_numpy()
    yb = df["统一标签"].astype(int).to_numpy()
    split = df["数据集划分"].astype(str).to_numpy()
    auth = df["作者"].fillna("未知作者").astype(str).to_numpy()

    tr = np.where(split == "train")[0]
    dv = np.where(split == "dev")[0]
    te = np.where(split == "test_locked")[0]

    checks = {
        "manifest_rows": int(len(man)),
        "binary_label_is_reads_ge_100k": bool((((df["阅读量"] >= 100000).astype(int) == yb).all())),
        "author_overlap_train_dev": len(set(auth[tr]) & set(auth[dv])),
        "author_overlap_train_test": len(set(auth[tr]) & set(auth[te])),
        "author_overlap_dev_test": len(set(auth[dv]) & set(auth[te])),
        "locked_test_count": int((df["锁定状态"] == "已锁定").sum()),
    }

    out = {
        "n_total": int(len(df)),
        "n_authors": int(len(set(auth))),
        "split_sizes": {"train": int(len(tr)), "dev": int(len(dv)), "test_locked": int(len(te))},
        "label3_dist": {LABEL_NAMES[k]: int((y3 == k).sum()) for k in [0, 1, 2]},
        "label3_by_split": {s: {LABEL_NAMES[k]: int(((y3 == k) & (split == s)).sum()) for k in [0, 1, 2]}
                            for s in ["train", "dev", "test_locked"]},
        "binary_label_dist": {"高阅读量(>=10万)": int((yb == 1).sum()), "其他(<10万)": int((yb == 0).sum())},
        "checks": checks,
    }

    # ---------- 最笨基线：永远猜训练集多数类（中火） ----------
    maj = int(pd.Series(y3[tr]).mode()[0])
    base_te = np.full(len(te), maj)
    out["baseline_majority"] = {
        "rule": f"所有样本预测为「{LABEL_NAMES[maj]}」",
        "test_locked": metrics(y3[te], base_te),
        "dev": metrics(y3[dv], np.full(len(dv), maj)),
    }

    # ---------- 主任务：三分类（仅简介文本） ----------
    feat, clf = fit_model(texts, y3, tr)
    pred_dv = clf.predict(feat.transform([texts[i] for i in dv]))
    pred_te = clf.predict(feat.transform([texts[i] for i in te]))
    names3 = [LABEL_NAMES[i] for i in [0, 1, 2]]
    out["final_3class"] = {
        "config": CFG,
        "dev": {**metrics(y3[dv], pred_dv),
                "report": classification_report(y3[dv], pred_dv, target_names=names3, digits=3, output_dict=True),
                "confusion": confusion_matrix(y3[dv], pred_dv, labels=[0, 1, 2]).tolist()},
        "test_locked": {**metrics(y3[te], pred_te),
                        "report": classification_report(y3[te], pred_te, target_names=names3, digits=3, output_dict=True),
                        "confusion": confusion_matrix(y3[te], pred_te, labels=[0, 1, 2]).tolist()},
    }

    # 逐条预测结果（锁定测试集）
    proba_te = clf.predict_proba(feat.transform([texts[i] for i in te]))
    pred_df = pd.DataFrame({
        "书籍ID": df["书籍ID"].to_numpy()[te],
        "真实三档": [LABEL_NAMES[v] for v in y3[te]],
        "预测三档": [LABEL_NAMES[v] for v in pred_te],
        "原始概率_不火": np.round(proba_te[:, 0], 4),
        "原始概率_中火": np.round(proba_te[:, 1], 4),
        "原始概率_大火": np.round(proba_te[:, 2], 4),
        "是否预测正确": (pred_te == y3[te]).astype(int),
    })
    pred_df.to_csv(os.path.join(BASE, "predictions_test_locked.csv"), index=False, encoding="utf-8-sig")

    # ---------- 对照：同一模型配置，高阅读量二分类 ----------
    feat_b, clf_b = fit_model(texts, yb, tr)
    pb_dv = clf_b.predict(feat_b.transform([texts[i] for i in dv]))
    pb_te = clf_b.predict(feat_b.transform([texts[i] for i in te]))
    out["aux_binary_high_reads"] = {
        "label": "阅读量>=100000 为高阅读量（1），否则 0",
        "dev": {"macro_f1": round(float(f1_score(yb[dv], pb_dv, average="macro")), 4),
                "accuracy": round(float(accuracy_score(yb[dv], pb_dv)), 4), "n": int(len(dv))},
        "test_locked": {"macro_f1": round(float(f1_score(yb[te], pb_te, average="macro")), 4),
                        "accuracy": round(float(accuracy_score(yb[te], pb_te)), 4), "n": int(len(te)),
                        "report": classification_report(yb[te], pb_te, target_names=["其他(<10万)", "高阅读量(>=10万)"],
                                                        digits=3, output_dict=True)},
    }

    # ---------- 分组审计（锁定测试集，三分类） ----------
    te_df = df.iloc[te].copy()
    te_df["真实"] = y3[te]
    te_df["预测"] = pred_te
    te_df["正确"] = (pred_te == y3[te]).astype(int)
    te_df["简介长度段"] = pd.cut(te_df["剧情简介"].astype(str).str.len(), bins=[0, 150, 300, 10000],
                             labels=["短(<150字)", "中(150-300字)", "长(>300字)"])
    te_df["含方括号卖点"] = te_df["剧情简介"].astype(str).str.contains("【").map({True: "是", False: "否"})

    audit = {}
    for dim in ["频道", "主分类", "真实", "简介长度段", "含方括号卖点"]:
        rows = []
        for key, g in te_df.groupby(dim, observed=True):
            rows.append({"分组": str(key), "样本数": int(len(g)),
                         "准确率": round(float(g["正确"].mean()), 4),
                         "MacroF1": round(float(f1_score(g["真实"], g["预测"], average="macro")), 4)
                         if g["真实"].nunique() > 1 else None})
        rows.sort(key=lambda r: r["样本数"], reverse=True)
        audit[dim] = rows
    out["group_audit_test_locked"] = audit

    with open(os.path.join(BASE, "eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)

    summary = {
        "split_sizes": out["split_sizes"],
        "baseline_test_locked_macro_f1": out["baseline_majority"]["test_locked"]["macro_f1"],
        "final_test_locked_macro_f1": out["final_3class"]["test_locked"]["macro_f1"],
        "final_test_locked_accuracy": out["final_3class"]["test_locked"]["accuracy"],
        "final_dev_macro_f1": out["final_3class"]["dev"]["macro_f1"],
        "aux_binary_test_macro_f1": out["aux_binary_high_reads"]["test_locked"]["macro_f1"],
        "checks": checks,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n分组审计（test_locked）：")
    for dim, rows in audit.items():
        print(f"  [{dim}]", [(r["分组"], r["样本数"], r["准确率"]) for r in rows[:6]])


if __name__ == "__main__":
    main()
