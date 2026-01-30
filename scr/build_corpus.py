import re
from bs4 import BeautifulSoup
import requests
import json
import time

# utils
def clean_text(s: str) -> str:
    text = BeautifulSoup(s, "html.parser").get_text(" ", strip=True)
    text = re.sub(r"\s+", "", text).strip()
    return text

def fetch_page(page: int, payload_base: dict, API: str, headers: dict):
    payload = dict(payload_base)
    payload["page"] = page
    r = requests.post(API, json=payload, headers=headers, timeout=20)
    r.raise_for_status()
    j = r.json()
    data = j.get("data", {})
    records = data.get("records", [])
    total = data.get("total", None)
    return records, total

# meta
API = "http://search.people.cn/search-platform/front/search"
KEYWORD = "中华民族共同体"

payload_base = {
    "belongsId": [],
    "endTime": 0,
    "hasContent": True,
    "hasTitle": True,
    "isFuzzy": False,   # False = 精确匹配
    "key": KEYWORD,
    "limit": 10,
    "page": 1,
    "sortType": 0,
    "startTime": 0,
    "type": 0
}

headers = {
    "User-Agent": "Mozilla/5.0",
    "Content-Type": "application/json",
    "Origin": "http://search.people.cn",
    "Referer": "http://search.people.cn/",
    "Accept": "application/json, text/plain, */*",
}

# main
def main(out_jsonl="dataset.jsonl", max_pages=200):
    seen = set()
    all_rows = []
    
    for p in range(1, max_pages + 1):
        records, total = fetch_page(p, payload_base, API, headers)
        print(f"[page {p}/{max_pages}] records={len(records)} total={total}")

        if not records:
            break

        for rec in records:
            url = rec.get("url", "").strip()
            if not url or url in seen:
                continue
            seen.add(url)

            row = {
                "title": rec.get("title", ""),
                "content": rec.get("contentOriginal", "")
            }
            all_rows.append(row)

        time.sleep(0.8)

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i, r in enumerate(all_rows):
            text = (r.get("title", "") + "\n" + r.get("content", "")).strip()
            if not text:
                continue
            f.write(json.dumps({
                "doc_id": f"{i:06d}",
                "text": clean_text(text)
            }, ensure_ascii=False) + "\n")

    print(f"Saved JSONL: {out_jsonl}")

if __name__ == "__main__":
    main(out_jsonl="dataset.jsonl", max_pages=200)
