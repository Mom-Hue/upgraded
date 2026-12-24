# -*- coding: utf-8 -*-
"""采集番茄小说真实数据：阅读量 + 剧情简介 + 元信息。"""
import json
import time
import csv
import os
import random
import urllib.parse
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
        except Exception as e:
            if i == retries - 1:
                return None
            time.sleep(0.6 * (i + 1))
    return None

def fetch_rank(category_id, gender, rank_mold, offset):
    q = urllib.parse.urlencode({
        "app_id": 2503, "rank_list_type": 3, "offset": offset, "limit": 10,
        "category_id": category_id, "rank_version": "", "gender": gender,
        "rankMold": rank_mold,
    })
    d = get_json(BASE + "/api/rank/category/list?" + q)
    if not d or d.get("code") != 0:
        return []
    return (d.get("data") or {}).get("book_list") or []

def main():
    cache_path = os.path.join(OUT_DIR, "candidates.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as fp:
            candidates = {x["book_id"]: x for x in json.load(fp)}
        print("复用已采集候选池:", len(candidates), flush=True)
    else:
        candidates = None

    if candidates is None:
        # 1. 读取榜单分类配置
        cfg = get_json(BASE + "/api/config/list?config_key=serial_rank_category_list_common")
    cats = (cfg.get("data") or {}).get("list") or []
    # 去重 (category_id, gender)
    tasks = []
    seen_cat = set()
    for c in cats:
        cid = c["id"]
        gender = 1 if "male" in c["group"] else 0
        key = (cid, gender)
        if key in seen_cat:
            continue
        seen_cat.add(key)
        for mold in (1, 2):       # 1=阅读榜 2=新书榜
            for off in (0, 10, 20, 30, 40, 50, 60):  # 每榜前70本
                tasks.append((cid, gender, mold, off))
    print("榜单请求任务数:", len(tasks), "类别数:", len(seen_cat), flush=True)

    # 2. 收集候选池
    candidates = {}   # bookId -> info
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fetch_rank, *t): t for t in tasks}
        done = 0
        for f in as_completed(futs):
            done += 1
            for b in f.result() or []:
                bid = str(b.get("bookId") or "")
                rc = int(b.get("read_count") or 0)
                if not bid or rc <= 0:
                    continue
                if bid not in candidates or rc > candidates[bid]["rank_read_count"]:
                    candidates[bid] = {
                        "book_id": bid,
                        "rank_read_count": rc,
                        "rank_category_id": b.get("curent_category_id"),
                        "rank_mold": futs[f][2],
                        "rank_pos": b.get("currentPos"),
                        "word_number": int(b.get("wordNumber") or 0),
                        "creation_status": b.get("creationStatus"),
                    }
            if done % 60 == 0:
                print(f"  榜单进度 {done}/{len(tasks)}, 候选书 {len(candidates)}", flush=True)

    print("候选池总数:", len(candidates), flush=True)
    with open(os.path.join(OUT_DIR, "candidates.json"), "w", encoding="utf-8") as fp:
        json.dump(list(candidates.values()), fp, ensure_ascii=False)

    # 3. 分层抽样：覆盖高/中/低阅读量，共 600 本
    # 按阅读量排序后，从各分位段均匀取，保证训练分类器有正有负
    vals = sorted(candidates.values(), key=lambda x: x["rank_read_count"], reverse=True)
    target = 600
    # 先按 10 个分位桶，每桶取 60 本（不足则从其他桶补）
    buckets = [[] for _ in range(10)]
    n = len(vals)
    for idx, v in enumerate(vals):
        b = min(9, idx * 10 // n)
        buckets[b].append(v)
    picked = []
    for b in buckets:
        random.Random(42 + b).shuffle(b)
        picked.extend(b[:60])
    # 去重并补足到 600
    uniq = {}
    for v in picked:
        uniq[v["book_id"]] = v
    if len(uniq) < target:
        rest = [v for v in vals if v["book_id"] not in uniq]
        random.Random(99).shuffle(rest)
        for v in rest:
            if len(uniq) >= target:
                break
            uniq[v["book_id"]] = v
    final = list(uniq.values())[:target]
    random.Random(7).shuffle(final)
    print("最终选中:", len(final), flush=True)

    # 4. 并发补全详情（明文简介、阅读量、分类等）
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
        cat_names = []
        gender = ""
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

    print("最终有效数据:", len(results), flush=True)
    with open(os.path.join(OUT_DIR, "fanqie_600_raw.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=1)

    cols = ["book_id", "book_name", "author", "gender", "category", "abstract",
            "read_count", "word_number", "creation_status", "status",
            "last_publish_time", "author_desc", "rank_mold", "rank_pos", "url"]
    with open(os.path.join(OUT_DIR, "fanqie_600.csv"), "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in cols})
    print("已导出 fanqie_600.csv 与 fanqie_600_raw.json", flush=True)

if __name__ == "__main__":
    main()
