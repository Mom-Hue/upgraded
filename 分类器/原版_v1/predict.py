# -*- coding: utf-8 -*-
"""预测一段小说简介成为爆款的潜力（小火 / 中火 / 大火）。

用法：
    python predict.py "这里粘贴简介正文"
    python predict.py --file synopsis.txt
    echo "简介正文" | python predict.py
    python predict.py "简介正文" --json
"""
import argparse
import json
import os
import sys
import numpy as np
import joblib

from features import clean_text, craft_features, HUMAN_READABLE

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib")


def explain(text: str, bundle: dict):
    feat, clf = bundle["feat"], bundle["clf"]
    X = feat.transform([clean_text(text)])
    proba = clf.predict_proba(X)[0]
    cls = int(np.argmax(proba))
    coef = clf.coef_[cls]
    row = X.toarray().ravel()

    items = []
    for kind, names, start, end in feat.feature_blocks():
        for nm, val, c in zip(names, row[start:end], coef[start:end]):
            if val <= 0:
                continue
            items.append((float(c * val), kind, nm, float(val)))
    items.sort(key=lambda x: x[0], reverse=True)
    positives = [x for x in items if x[0] > 0][:8]
    negatives = [x for x in items if x[0] < 0][-6:][::-1]

    craft_signals = []
    for sc, kind, nm, val in items:
        if kind == "craft" and nm in HUMAN_READABLE and abs(sc) > 0.02:
            craft_signals.append((sc, nm))
    craft_signals = craft_signals[:8]

    raw = craft_features(text)
    craft_diag = {
        "简介字数": int(raw["字数"]),
        "开篇钩子强度(0-10)": round(raw["首60字冲突悬念密度"], 2),
        "方括号卖点标签数": int(raw["方括号数"]),
        "冲突危机/每百字": round(raw["冲突危机_每百字"], 1),
        "情绪张力/每百字": round(raw["情绪张力_每百字"], 1),
        "悬念反转/每百字": round(raw["悬念反转_每百字"], 1),
        "爽点承诺/每百字": round(raw["爽点承诺_每百字"], 1),
        "叙事转折/每百字": round(raw["叙事转折_每百字"], 1),
        "有反差设定": bool(raw["有反差设定"]),
        "有明确目标": bool(raw["有明确目标"]),
        "有升级路径词": bool(raw["有升级路径词"]),
        "以方括号开头": bool(raw["以方括号开头"]),
        "含作者附注": bool(raw["有作者附注"]),
    }

    return {
        "label": bundle["label_names"][cls],
        "label_id": cls,
        "probabilities": {bundle["label_names"][i]: round(float(proba[i]), 4) for i in [0, 1, 2]},
        "positive_signals": [{"signal": nm, "type": kind, "weight": round(sc, 4)} for sc, kind, nm, _ in positives],
        "negative_signals": [{"signal": nm, "type": kind, "weight": round(sc, 4)} for sc, kind, nm, _ in negatives],
        "craft_signals": [{"signal": nm, "weight": round(sc, 4)} for sc, nm in craft_signals],
        "craft_diagnostics": craft_diag,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="简介文本")
    ap.add_argument("--file", help="从 UTF-8 文本文件读取简介")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="模型路径")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出")
    args = ap.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
    elif args.text:
        text = args.text
    else:
        text = sys.stdin.read()
    if not text.strip():
        ap.error("简介内容为空")

    if not os.path.exists(args.model):
        ap.error(f"找不到模型 {args.model}，请先运行 train.py")

    bundle = joblib.load(args.model)
    res = explain(text, bundle)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    print("=" * 50)
    print(f"预测结论：{res['label']}")
    for k, v in res["probabilities"].items():
        print(f"  {k}: {v * 100:5.1f}%")
    print("\n主要加分信号（词句 / 手法）：")
    for x in res["positive_signals"]:
        print(f"  + {x['weight']:+.3f}  {x['signal']}")
    print("\n主要减分信号：")
    for x in res["negative_signals"]:
        print(f"  - {x['weight']:+.3f}  {x['signal']}")
    if res["craft_signals"]:
        print("\n重点写作手法贡献：")
        for x in res["craft_signals"]:
            print(f"  {x['weight']:+.3f}  {x['signal']}")
    print("\n写作手法体检：")
    for k, v in res["craft_diagnostics"].items():
        print(f"  {k}: {v}")
    print("=" * 50)
    cfg = bundle.get("config", {})
    print(f"模型交叉验证 macro-F1={cfg.get('cv_f1_macro', 0):.3f}，"
          f"留出集 macro-F1={cfg.get('holdout_f1_macro', 0):.3f}；仅供选题参考，非结果保证。")


if __name__ == "__main__":
    main()
