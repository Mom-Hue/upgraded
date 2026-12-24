# -*- coding: utf-8 -*-
"""从已采集候选池分层抽样600本，补全明文简介与阅读量并导出。"""
import json
import time
import csv
import os
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://fanqienovel.com"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
HEADERS = {"User-Agent": UA, "Referer": BASE + "/"}

def get_json(url, retries=3, timeout=20):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if i == retries - 1:
                return None
            time.sleep(0.6 * (i + 1))
    return None

def main():
    with open(os.path.join(OUT_DIR, "candidates.json"), "r", encoding="utf-8") as fp:
        cand = {x["book_id"]: x for x in json.load(fp)}
    print("候选池:", len(cand), flush=True)

    # 分层抽样：按阅读量降序分10桶，每桶取60本
    vals = sorted(cand.values(), key=lambda x: x["rank_read_count"], reverse=True)
    n = len(vals)
    buckets = [[] for _ in range(10)]
    for idx, v in enumerate(vals):
        buckets[min(9, idx * 10 // n)].append(v)
    picked = {}
    for i, bucket in enumerate(buckets):
        random.Random(42 + i).shuffle(bucket)
        for v in bucket[:60]:
            picked[v["book_id"]] = v
    rest = [v for v in vals if v["book_id"] not in picked]
    random.Random(99).shuffle(rest)
    for v in rest:
        if len(picked) >= 600:
            break
        picked[v["book_id"]] = v
    final = list(picked.values())[:600]
    random.Random(7).shuffle(final)
    print("选中:", len(final), flush=True)

    def fetch_detail(c):
        d = get_json(BASE + "/api/book/info?bookId=" + c["book_id"], retries=3)
        if not d or d.get("code") != 0 or not d.get("data"):
            return None
        info = d["data"]
        abstract = (info.get("abstract") or "").strip()
        read_count = int(info.get("readCount") or c["rank_read_count"] or 0)
        if not abstract or read_count <= 0:
            return None
        cats_v2 = info.get("categoryV2") or []
        if isinstance(cats_v2, str):
            try:
                cats_v2 = json.loads(cats_v2)
            except Exception:
                cats_v2 = []
        cat_names, gender = [], ""
        for cv in cats_v2:
            if isinstance(cv, dict) and cv.get("Name"):
                cat_names.append(cv["Name"])
                if gender == "":
                    gender = "男频" if cv.get("Gender") == 1 else "女频"
        return {
            "book_id": c["book_id"],
            "book_name": (info.get("bookName") or "").strip(),
            "author": (info.get("author") or info.get("authorName") or "").strip(),
            "gender": gender,
            "category": "/".join(cat_names),
            "abstract": abstract,
            "read_count": read_count,
            "word_number": int(info.get("wordNumber") or 0),
            "creation_status": info.get("creationStatus"),
            "status": info.get("status"),
            "last_publish_time": info.get("lastPublishTime"),
            "author_desc": (info.get("description") or "").strip(),
            "rank_mold": c["rank_mold"],
            "rank_pos": c["rank_pos"],
            "url": BASE + "/page/" + c["book_id"],
        }

    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_detail, c): c for c in final}
        done = 0
        for f in as_completed(futs):
            done += 1
            r = f.result()
            if r:
                results.append(r)
            if done % 100 == 0:
                print(f"  详情进度 {done}/{len(final)}, 有效 {len(results)}", flush=True)

    # 阅读量分档辅助列（基于本样本分位数，供建模参考）
    ordered = sorted(results, key=lambda x: x["read_count"])
    n = len(ordered)
    for i, r in enumerate(ordered):
        q = min(3, i * 4 // n) + 1          # 1=最低25% ... 4=最高25%
        r["heat_quartile"] = q
        r["is_hot_top25"] = 1 if q == 4 else (0 if q == 1 else "")
    results.sort(key=lambda x: -x["read_count"])

    print("最终有效数据:", len(results), flush=True)
    with open(os.path.join(OUT_DIR, "fanqie_600_raw.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=1)

    cols = ["book_id", "book_name", "author", "gender", "category", "abstract",
            "read_count", "heat_quartile", "is_hot_top25", "word_number",
            "creation_status", "status", "last_publish_time", "author_desc",
            "rank_mold", "rank_pos", "url"]
    with open(os.path.join(OUT_DIR, "fanqie_600.csv"), "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in cols})
    print("已导出", flush=True)

if __name__ == "__main__":
    main()
