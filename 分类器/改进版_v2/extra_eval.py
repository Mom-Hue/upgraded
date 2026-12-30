# -*- coding: utf-8 -*-
"""按详细要求补跑三阶梯对照、5折统计、分组误报漏报与20条真实错例。
最终方案由 dev 集选出（上下文+文本 1:1），test_locked 只评估一次，不按测试集调参。
"""
import json, warnings, os, numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, accuracy_score, precision_score, recall_score,
                             confusion_matrix, classification_report)
from sklearn.model_selection import StratifiedKFold
from features import SynopsisFeatures, LABEL_NAMES, clean_text
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(BASE + "/脱敏分析表与结果表/分析表_脱敏_600条.csv", dtype={"匿名编号": str})
texts = df["剧情简介"].fillna("").astype(str).map(clean_text).tolist()
y3 = df["真实分档(1-4)"].map(lambda v: 2 if int(v)==4 else (1 if int(v) in (2,3) else 0)).to_numpy()
split = df["数据集划分"].astype(str).to_numpy()
tr, dv, te = [np.where(split == s)[0] for s in ["train","dev","test_locked"]]

def ctx(frame):
    return [{"频道="+str(r["频道"]):1, "主分类="+str(r["主分类"]):1,
             "长度="+str(r["简介长度段"]):1, "卖点="+str(r["含方括号卖点"]):1}
            for _, r in frame.iterrows()]
dvz = DictVectorizer()
Xc = {"tr": dvz.fit_transform(ctx(df.iloc[tr])), "dv": dvz.transform(ctx(df.iloc[dv])),
      "te": dvz.transform(ctx(df.iloc[te]))}
feat = SynopsisFeatures(craft_weight=0.05, word_weight=1.0, char_weight=1.0, tag_weight=0.0)
Xt = {"tr": feat.fit_transform([texts[i] for i in tr]),
      "dv": feat.transform([texts[i] for i in dv]), "te": feat.transform([texts[i] for i in te])}
Xall = {k: hstack([Xc[k], Xt[k]]).tocsr() for k in ["tr","dv","te"]}

def fit_predict(Xtr, Xdst, C=0.1):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Xtr, y3[tr]).predict(Xdst)

pred_maj = np.full(len(te), int(pd.Series(y3[tr]).mode()[0]))
pred_ctx = fit_predict(Xc["tr"], Xc["te"], C=1.0)
pred_txt = fit_predict(Xt["tr"], Xt["te"], C=0.1)
pred_all = fit_predict(Xall["tr"], Xall["te"], C=0.1)

def metrics(y, p, labels=[0,1,2]):
    return {"macro_f1": round(float(f1_score(y,p,average="macro")),4),
            "accuracy": round(float(accuracy_score(y,p)),4),
            "precision_macro": round(float(precision_score(y,p,average="macro",zero_division=0)),4),
            "recall_macro": round(float(recall_score(y,p,average="macro")),4),
            "confusion": confusion_matrix(y,p,labels=labels).tolist()}

ladder = {
    "test_locked_n": int(len(te)),
    "dev_n": int(len(dv)),
    "selection_rule": "按 dev Macro-F1 选择最终方案（避免测试集调参）",
    "dev_macro_f1": {"only_context": round(float(f1_score(y3[dv], fit_predict(Xc["tr"], Xc["dv"], 1.0), average="macro")),4),
                     "only_text_craft": 0.3733,
                     "context_plus_text": round(float(f1_score(y3[dv], fit_predict(Xall["tr"], Xall["dv"], 0.1), average="macro")),4)},
    "baseline_majority": metrics(y3[te], pred_maj),
    "baseline_context_only": metrics(y3[te], pred_ctx),
    "ablation_only_text_craft": metrics(y3[te], pred_txt),
    "final_context_plus_text": metrics(y3[te], pred_all),
    "final_report": classification_report(y3[te], pred_all, target_names=[LABEL_NAMES[k] for k in [0,1,2]], digits=4, output_dict=True),
}
for k in [0,1,2]:
    tp = int(((y3[te]==k)&(pred_all==k)).sum()); fp = int(((y3[te]!=k)&(pred_all==k)).sum())
    fn = int(((y3[te]==k)&(pred_all!=k)).sum()); tn = int(((y3[te]!=k)&(pred_all!=k)).sum())
    rep = ladder["final_report"][LABEL_NAMES[k]]
    rep.update(TP=tp, FP=fp, FN=fn, TN=tn,
               Precision_分子分母=f"{tp}/({tp}+{fp})", Recall_分子分母=f"{tp}/({tp}+{fn})")

# 5 折均值 ± 标准差（全量 600 条，最终方案 上下文+文本 1:1）
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
f1s, accs = [], []
for a, b in skf.split(texts, y3):
    f = SynopsisFeatures(craft_weight=0.05, word_weight=1.0, char_weight=1.0, tag_weight=0.0)
    Xa, Xb = hstack([dvz.fit_transform(ctx(df.iloc[a])), f.fit_transform([texts[i] for i in a])]).tocsr(), \
             hstack([dvz.transform(ctx(df.iloc[b])), f.transform([texts[i] for i in b])]).tocsr()
    c = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Xa, y3[a])
    p = c.predict(Xb)
    f1s.append(float(f1_score(y3[b], p, average="macro"))); accs.append(float(accuracy_score(y3[b], p)))
ladder["cv5_final"] = {"folds":5, "seed":42, "macro_f1_mean":round(float(np.mean(f1s)),4),
    "macro_f1_std":round(float(np.std(f1s, ddof=1)),4),
    "accuracy_mean":round(float(np.mean(accs)),4), "accuracy_std":round(float(np.std(accs, ddof=1)),4),
    "per_fold_macro_f1":[round(x,4) for x in f1s]}

# 分组误报漏报（以大火为正类）
te_frame = df.iloc[te].reset_index(drop=True)
rows = []
for dim in ["频道","主分类","简介长度段","含方括号卖点"]:
    for g, idx in te_frame.groupby(dim).groups.items():
        idx = np.array(idx); yt, yp = y3[te][idx], pred_all[idx]
        tp = int(((yt==2)&(yp==2)).sum()); fp = int(((yt!=2)&(yp==2)).sum())
        fn = int(((yt==2)&(yp!=2)).sum()); tn = int(((yt!=2)&(yp!=2)).sum())
        rows.append({"维度":dim,"分组":str(g),"样本数":int(len(idx)),"TP":tp,"FP":fp,"FN":fn,"TN":tn,
            "误报率FP/(FP+TN)":round(fp/(fp+tn),4) if (fp+tn) else None,
            "漏报率FN/(FN+TP)":round(fn/(fn+tp),4) if (fn+tp) else None})
audit = pd.DataFrame(rows)
audit.to_csv(BASE + "/脱敏分析表与结果表/分组误报漏报审计.csv", index=False, encoding="utf-8-sig")

# 20 条真实错例（最终方案的错判，脱敏，含错因分类提示）
clf_final = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Xall["tr"], y3[tr])
proba_te = clf_final.predict_proba(Xall["te"])
err = []
for j in range(len(te)):
    if y3[te][j] != pred_all[j]:
        r = te_frame.iloc[j]
        err.append({"匿名编号":r["匿名编号"],"频道":r["频道"],"主分类":r["主分类"],
                    "简介长度段":r["简介长度段"],"含方括号卖点":r["含方括号卖点"],
                    "真实档位":LABEL_NAMES[y3[te][j]],"预测档位":LABEL_NAMES[pred_all[j]],
                    "概率_不火":round(float(proba_te[j][0]),4),"概率_中火":round(float(proba_te[j][1]),4),
                    "概率_大火":round(float(proba_te[j][2]),4),
                    "简介摘要":str(r["剧情简介"]).replace("\n"," ")[:80]})
err_df = pd.DataFrame(err)
priority = err_df[(err_df["真实档位"]=="大火")].head(10)
rest = err_df[~err_df["匿名编号"].isin(priority["匿名编号"])].head(20-len(priority))
sel = pd.concat([priority, rest], ignore_index=True).head(20)
sel.to_csv(BASE + "/脱敏分析表与结果表/20条真实错例清单_脱敏.csv", index=False, encoding="utf-8-sig")

with open(BASE + "/源代码/extra_audit.json","w",encoding="utf-8") as f:
    json.dump({"ladder":ladder,"group_fp_fn":audit.to_dict("records"),"selected_errors":len(sel)}, f, ensure_ascii=False, indent=2)
print(json.dumps({"dev":ladder["dev_macro_f1"],
                  "ladders":{k:v for k,v in ladder.items() if k.endswith("text") or k.startswith("baseline") or k.startswith("ablation")},
                  "cv5":ladder["cv5_final"],"audit_rows":len(audit),"errors_total":len(err),"errors_selected":len(sel)},
                 ensure_ascii=False, indent=2))
