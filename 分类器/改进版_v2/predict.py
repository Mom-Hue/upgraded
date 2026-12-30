# -*- coding: utf-8 -*-
"""预测一段小说简介成为爆款的潜力（不火 / 中火 / 大火）。

输出的是 0-100「爆款潜力分」：按 600 条真实样本的折外大火概率排序映射，
把高热度区间拉开到 75-95、低热度区间压到 3-30，同时保留模型原始概率作透明备注。

用法：
    python predict.py "这里粘贴简介"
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


def potential_score(p_big: float, ref_proba) -> int:
    """把模型大火概率映射为 3-97 的潜力分（基于训练集排序分布，单调且保留顺序）。"""
    ref = np.asarray(ref_proba, dtype=float)
    rank = float(np.searchsorted(np.sort(ref), p_big, side="left") / max(len(ref), 1))
    return int(round(3 + 94 * min(max(rank, 0.0), 1.0)))


def diagnose(raw: dict, neg_signals: list[dict]) -> list[str]:
    """直截了当地列出简介的硬伤，不做安慰性表述。"""
    issues = []
    if raw["首60字冲突悬念密度"] < 0.3:
        issues.append("开篇前 60 字没有有效钩子：缺冲突、悬念或金手指信号，第一屏留不住人")
    if raw["冲突危机_每百字"] < 2.5:
        issues.append("冲突密度不足：没有死亡、追杀、背叛、绝境这类必须追下去的压迫感")
    if raw["爽点承诺_每百字"] < 0.6:
        issues.append("爽点预期太弱：系统、无敌、打脸、逆袭、升级的兑现承诺不清楚")
    if not raw["有明确目标"]:
        issues.append("主角要什么没写清：主线目标悬空，读者不知道为什么追更")
    if not raw["有反差设定"]:
        issues.append("没有身份/处境/真相反差：平铺直叙，缺「本以为…其实…」的翻转")
    if raw["悬念反转_每百字"] < 1.0:
        issues.append("悬念铺垫不足：没有「竟然 / 却不知 / 幕后 / 真相」这类勾子")
    if not raw["有方括号题材标签"] and not raw["以方括号开头"]:
        issues.append("缺少【】卖点标签：在番茄推荐流里第一眼认不出题材和核心爽点")
    if raw["有作者附注"]:
        issues.append("简介夹带作者碎碎念或更新说明，稀释卖点，属于明显减分项")
    if raw["情绪张力_每百字"] < 0.5:
        issues.append("情绪强度几乎为零：读不出不甘、屈辱、愤怒或恐惧")
    if raw["字数"] < 160:
        issues.append("信息量太薄：设定、人物、矛盾都没铺开")
    if raw["叙事转折_每百字"] < 1.5:
        issues.append("叙事缺推进节奏：没有「直到 / 然而 / 从此 / 一步步」的升级路径")
    if raw["有免责声明"]:
        issues.append("结尾塞「纯属虚构、如有雷同」套话，浪费简介收尾的钩子位")

    if len(issues) < 3:
        for x in neg_signals:
            if x["type"] == "craft" and x["signal"] not in "；".join(issues):
                issues.append(f"模型扣分点：{x['signal']}（权重 {x['weight']:+.3f}）")
            if len(issues) >= 3:
                break
    return issues[:7]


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
    pos_list = [{"signal": nm, "type": kind, "weight": round(sc, 4)} for sc, kind, nm, _ in positives]
    neg_list = [{"signal": nm, "type": kind, "weight": round(sc, 4)} for sc, kind, nm, _ in negatives]
    score = potential_score(float(proba[2]), bundle.get("ref_proba"))
    label = bundle["label_names"][cls]
    verdict = {
        "大火": f"潜力分 {score}：落在你这 600 条样本的高热度区间，但下面的问题仍要改",
        "中火": f"潜力分 {score}：卡在中档，离爆款还差一口气，问题很明确",
        "不火": f"潜力分 {score}：明显落在低热度区间，按现在这个写法不建议直接开书",
    }[label]

    return {
        "label": label,
        "label_id": cls,
        "potential_score": score,
        "raw_big_probability": round(float(proba[2]), 4),
        "probabilities": {bundle["label_names"][i]: round(float(proba[i]), 4) for i in [0, 1, 2]},
        "verdict": verdict,
        "problems": diagnose(raw, neg_list),
        "positive_signals": pos_list,
        "negative_signals": neg_list,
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
    print(f"爆款潜力分：{res['potential_score']} / 100   结论：{res['label']}")
    print(res["verdict"])
    print("\n【必须解决的问题】")
    for i, p in enumerate(res["problems"], 1):
        print(f"  {i}. {p}")
    print("\n模型原始大火概率：" + f"{res['raw_big_probability'] * 100:.1f}%"
          + "（潜力分按 600 条样本排序映射，非校准概率）")
    print("\n主要加分信号（词句 / 手法）：")
    for x in res["positive_signals"]:
        print(f"  + {x['weight']:+.3f}  {x['signal']}")
    print("\n主要减分信号：")
    for x in res["negative_signals"]:
        print(f"  - {x['weight']:+.3f}  {x['signal']}")
    print("\n写作手法体检：")
    for k, v in res["craft_diagnostics"].items():
        print(f"  {k}: {v}")
    print("=" * 50)
    cfg = bundle.get("config", {})
    print(f"模型 5 折 macro-F1={cfg.get('cv_f1_macro', 0):.3f}，"
          f"留出集 macro-F1={cfg.get('holdout_f1_macro', 0):.3f}")


if __name__ == "__main__":
    main()
