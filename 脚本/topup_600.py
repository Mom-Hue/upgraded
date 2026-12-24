# -*- coding: utf-8 -*-
"""补齐到600条并重新计算分档、导出CSV/JSON。"""
import json, time, csv, os, random, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://fanqienovel.com"
OUT = os.path.dirname(os.path.abspath(__file__))
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0 Safari/537.36",
           "Referer": BASE + "/"}

def get_json(url, retries=4, timeout=12):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.5 * (i + 1))
    return None

def fetch_detail(c):
    d = get_json(BASE + "/api/book/info?bookId=" + c["book_id"])
    if not d or d.get("code") != 0 or not d.get("data"):
        return None
    info = d["data"]
    abstract = (info.get("abstract") or "").strip()
    read_count = int(info.get("readCount") or c.get("rank_read_count") or 0)
    if not abstract or read_count <= 0:
        return None
    cats_v2 = info.get("categoryV2") or []
    if isinstance(cats_v2, str):
        try: cats_v2 = json.loads(cats_v2)
        except Exception: cats_v2 = []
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
        "rank_mold": c.get("rank_mold"),
        "rank_pos": c.get("rank_pos"),
        "url": BASE + "/page/" + c["book_id"],
    }

def main():
    results = json.load(open(os.path.join(OUT, "fanqie_600_raw.json"), encoding="utf-8"))
    have = {x["book_id"] for x in results}
    cand = {x["book_id"]: x for x in json.load(open(os.path.join(OUT, "candidates.json"), encoding="utf-8"))}
    print("现有:", len(results), "候选:", len(cand), flush=True)

    need = 600 - len(results)
    if need > 0:
        rest = [v for k, v in cand.items() if k not in have]
        random.Random(2026).shuffle(rest)
        batch = rest[:need + 40]  # 多备一些防失败
        extra = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(fetch_detail, c) for c in batch]
            for f in as_completed(futs):
                r = f.result()
                if r and r["book_id"] not in have:
                    have.add(r["book_id"])
                    extra.append(r)
                    if len(results) + len(extra) >= 600:
                        break
        results.extend(extra)
        print("补齐后:", len(results), flush=True)

    results = results[:600]
    ordered = sorted(results, key=lambda x: x["read_count"])
    n = len(ordered)
    for i, r in enumerate(ordered):
        q = min(3, i * 4 // n) + 1
        r["heat_quartile"] = q
        r["is_hot_top25"] = 1 if q == 4 else (0 if q == 1 else "")
    results.sort(key=lambda x: -x["read_count"])

    with open(os.path.join(OUT, "fanqie_600_raw.json"), "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=1)
    cols = ["book_id", "book_name", "author", "gender", "category", "abstract",
            "read_count", "heat_quartile", "is_hot_top25", "word_number",
            "creation_status", "status", "last_publish_time", "author_desc",
            "rank_mold", "rank_pos", "url"]
    with open(os.path.join(OUT, "fanqie_600.csv"), "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in cols})
    print("最终导出:", len(results), flush=True)

if __name__ == "__main__":
    main()
