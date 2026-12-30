# -*- coding: utf-8 -*-
"""训练番茄小说简介爆款潜力分类器。

标签映射（按阅读量分档）：
    4 档 -> 大火 (2)
    2~3 档 -> 中火 (1)
    1 档 -> 不火 (0)

仅使用「剧情简介」文本，排除阅读量、热度分档、榜单、字数、作者等事后信息。
"""
import argparse
import os
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score,
                             recall_score, classification_report, confusion_matrix)

from features import SynopsisFeatures, LABEL_NAMES, clean_text

warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

DEFAULT_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "数据", "番茄小说600条真实数据.xlsx")
if not os.path.exists(DEFAULT_DATA):
    DEFAULT_DATA = r"C:/Users/Administrator/Desktop/番茄小说600条真实数据.xlsx"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib")


def load_dataset(path: str, sheet=0):
    df = pd.read_excel(path, sheet_name=sheet)
    if "剧情简介" not in df.columns:
        raise ValueError("找不到「剧情简介」列，现有列：" + ", ".join(map(str, df.columns)))
    tier_col = "热度分档(1低-4高)" if "热度分档(1低-4高)" in df.columns else "热度分档"
    if tier_col not in df.columns:
        raise ValueError("找不到热度分档列")
    texts = df["剧情简介"].fillna("").astype(str).map(clean_text).tolist()
    y = df[tier_col].map(lambda v: 2 if int(v) == 4 else (1 if int(v) in (2, 3) else 0)).to_numpy()
    return texts, y, df


def build_fold_matrices(texts, y, folds, craft_w):
    """每个折单独拟合向量化器与标准化器，避免数据泄漏。"""
    cache = []
    for tr, va in folds:
        feat = SynopsisFeatures(craft_weight=craft_w, word_weight=1.0, char_weight=1.0, tag_weight=0.0)
        feat.fit([texts[i] for i in tr])
        cache.append((feat.transform([texts[i] for i in tr]), feat.transform([texts[i] for i in va])))
    return cache


def evaluate(cache, folds, y, C, class_weight):
    oof = np.zeros(len(y), dtype=int)
    for (tr, va), (X_tr, X_va) in zip(folds, cache):
        clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=2000, solver="lbfgs")
        clf.fit(X_tr, y[tr])
        oof[va] = clf.predict(X_va)
    return {
        "f1_macro": f1_score(y, oof, average="macro"),
        "accuracy": accuracy_score(y, oof),
        "balanced_acc": balanced_accuracy_score(y, oof),
        "big_recall": recall_score(y, oof, labels=[2], average="macro"),
        "small_recall": recall_score(y, oof, labels=[0], average="macro"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA, help="Excel 文件路径")
    ap.add_argument("--sheet", default=0, help="工作表名或序号")
    ap.add_argument("--out", default=DEFAULT_OUT, help="模型输出路径")
    args = ap.parse_args()

    texts, y, df = load_dataset(args.data, args.sheet)
    print(f"读取数据：{len(texts)} 条，列数 {df.shape[1]}")
    print("标签分布：" + ", ".join(f"{LABEL_NAMES[k]}={int((y == k).sum())}" for k in [0, 1, 2]))
    print(f"多数类基线准确率：{max(np.bincount(y)) / len(y):.3f}，macro-F1："
          f"{f1_score(y, np.full(len(y), 1), average='macro'):.3f}\n")

    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(texts, y))
    results = []
    for craft_w in [0.0, 0.05, 0.1]:
        cache = build_fold_matrices(texts, y, folds, craft_w)
        for C in [0.01, 0.03, 0.1]:
            for cw_cls in ["balanced", None]:
                m = evaluate(cache, folds, y, C, cw_cls)
                results.append((m["f1_macro"], m["big_recall"], m["accuracy"], craft_w, C, cw_cls))
                print(f"手法权重={craft_w:<5} C={C:<5} class_weight={str(cw_cls):8s} "
                      f"macroF1={m['f1_macro']:.3f} acc={m['accuracy']:.3f} "
                      f"大火召回={m['big_recall']:.3f} 不火召回={m['small_recall']:.3f}")

    results.sort(key=lambda r: (r[0], r[1]), reverse=True)
    best = results[0]
    _, _, _, craft_w, best_C, best_cw = best
    print("\n" + "=" * 70)
    print(f"交叉验证最优：手法权重={craft_w}, C={best_C}, class_weight={best_cw} "
          f"(macroF1={best[0]:.3f}, acc={best[2]:.3f}, 大火召回={best[1]:.3f})")

    # 独立留出集复核（20%）
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=2026)
    tr_idx, te_idx = next(sss.split(texts, y))
    feat_ho = SynopsisFeatures(craft_weight=craft_w, word_weight=1.0, char_weight=1.0, tag_weight=0.0)
    X_tr = feat_ho.fit_transform([texts[i] for i in tr_idx])
    X_te = feat_ho.transform([texts[i] for i in te_idx])
    clf_ho = LogisticRegression(C=best_C, class_weight=best_cw, max_iter=2000, solver="lbfgs")
    clf_ho.fit(X_tr, y[tr_idx])
    pred_ho = clf_ho.predict(X_te)
    ho_f1 = f1_score(y[te_idx], pred_ho, average="macro")
    ho_acc = accuracy_score(y[te_idx], pred_ho)
    print("\n留出集(120条)评估报告：")
    print(classification_report(y[te_idx], pred_ho, target_names=[LABEL_NAMES[i] for i in [0, 1, 2]], digits=3))
    print("混淆矩阵（行=真实，列=预测，顺序 不火/中火/大火）：")
    print(confusion_matrix(y[te_idx], pred_ho, labels=[0, 1, 2]))

    # 全量训练并保存
    final_feat = SynopsisFeatures(craft_weight=craft_w, word_weight=1.0, char_weight=1.0, tag_weight=0.0)
    X_all = final_feat.fit_transform(texts)
    final_clf = LogisticRegression(C=best_C, class_weight=best_cw, max_iter=2000, solver="lbfgs")
    final_clf.fit(X_all, y)

    # 用 5 折折外预测的大火概率作为「爆款潜力分」的排序参照分布（避免过拟合偏差）
    oof_big = np.zeros(len(y), dtype=float)
    cache_best = build_fold_matrices(texts, y, folds, craft_w)
    for (tr, va), (X_tr, X_va) in zip(folds, cache_best):
        clf_fold = LogisticRegression(C=best_C, class_weight=best_cw, max_iter=2000, solver="lbfgs")
        clf_fold.fit(X_tr, y[tr])
        oof_big[va] = clf_fold.predict_proba(X_va)[:, 2]

    bundle = {
        "feat": final_feat,
        "clf": final_clf,
        "label_names": LABEL_NAMES,
        "ref_proba": oof_big,
        "config": {
            "train_size": len(texts),
            "craft_weight": craft_w,
            "C": best_C,
            "class_weight": best_cw,
            "cv_f1_macro": float(best[0]),
            "cv_accuracy": float(best[2]),
            "cv_big_recall": float(best[1]),
            "holdout_f1_macro": float(ho_f1),
            "holdout_accuracy": float(ho_acc),
        },
    }
    joblib.dump(bundle, args.out)
    print(f"\n模型已保存：{args.out}")

    coef = final_clf.coef_[2] - final_clf.coef_[0]
    craft_scores = []
    for kind, names, start, end in final_feat.feature_blocks():
        if kind == "craft":
            craft_scores.extend(zip(coef[start:end], names))
    craft_scores.sort(key=lambda x: abs(x[0]), reverse=True)
    print("\n模型学到的最强写作手法信号（正数偏向大火，负数偏向不火）：")
    for sc, nm in craft_scores[:20]:
        print(f"  {nm:24s} {sc:+.3f}")


if __name__ == "__main__":
    main()
