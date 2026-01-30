import os
import json
import re
import time
from pathlib import Path

import requests

BASE_URL = "https://api.deepseek.com"  # 官方：也可用 https://api.deepseek.com/v1 :contentReference[oaicite:2]{index=2}
MODEL = "deepseek-chat"               # DeepSeek 常用 chat 模型名（官方可 /models 列出）:contentReference[oaicite:3]{index=3}

ACTANTS = ["Sender", "Receiver", "Subject", "Object", "Helper", "Opponent"]
NEG_WORDS = {"无", "没有", "未提及", "暂无", "不详", "None", "N/A"}
GENERIC = {"其他组织","有关部门","相关部门","相关单位","有关单位","有关方面","各有关方面","各方","相关组织"}

PROMPT_TEMPLATE = """You are an information extraction system.

Task:
Extract Greimas Actantial Model roles from the Chinese news article.

You MUST output ONLY one valid JSON object with EXACTLY these six keys:
Sender, Receiver, Subject, Object, Helper, Opponent.

Definitions (important):
- Sender: the institution or authority that initiates, proposes, or announces the action.
- Subject: the main actor that carries out the action.
- Receiver: people or groups that benefit from or are affected by the action.
- Helper: concrete supporting actors (organizations, persons, groups). Do NOT include abstract ideas.
- Opponent: concrete opposing forces, problems, risks, or obstacles explicitly mentioned.
- Object: goals, issues, policies, events, or outcomes (short noun phrases).

Hard constraints:
- Sender / Subject / Receiver / Helper MUST be CONCRETE ENTITIES
  (persons, organizations, governments, institutions, named groups).
- Do NOT put abstract concepts (思想, 理念, 方略, 精神, 制度, 政策) into entity roles.
- Object may contain abstract goals, but must be short noun phrases.
- Each array must contain 0 to 3 items only.
- If information is not mentioned, output [].
- Prefer the most salient and representative entities. Do NOT list marginal actors.

Output rules (STRICT):
- Output ONLY one JSON OBJECT (not a list).
- Do NOT use Markdown or code fences.
- Use double quotes for all strings and keys.
- All six keys must be present, even if empty.
- No trailing text after the JSON.
- If you are about to output a JSON array/list, STOP and output a JSON object instead.

Article:
{article}

JSON:
"""

# utils
def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def append_fail(path, doc_id, raw):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"doc_id": doc_id, "raw": raw}, ensure_ascii=False) + "\n")

def read_done_ids(path):
    if not Path(path).exists():
        return set()
    done = set()
    for line in open(path, encoding="utf-8"):
        try:
            done.add(json.loads(line)["doc_id"])
        except Exception:
            pass
    return done

def extract_json_block(text: str):
    text = text.strip()
    # 去掉 ```json ... ``` code fence
    text = re.sub(r"```json|```", "", text, flags=re.IGNORECASE).strip()

    # 直接 parse
    try:
        return json.loads(text)
    except Exception:
        pass

    # 找所有 {...}，从后往前试
    blocks = re.findall(r"\{[\s\S]*?\}", text)
    for blk in reversed(blocks):
        try:
            return json.loads(blk)
        except Exception:
            continue
    return None

def normalize(obj):
    out = {a: [] for a in ACTANTS}
    if not isinstance(obj, dict):
        return out
    for a in ACTANTS:
        v = obj.get(a, [])
        if isinstance(v, list):
            out[a] = [str(x).strip() for x in v if str(x).strip()]
    return out

def postprocess(rec: dict, max_items: int = 3) -> dict:
    # 1) drop neg words like "无"
    for k in ["Sender","Receiver","Subject","Helper","Opponent"]:
        rec[k] = [(x or "").strip() for x in rec.get(k, [])]
        rec[k] = [x for x in rec[k] if x and x not in NEG_WORDS]

    # 2) drop generic fillers
    for k in ["Sender","Receiver","Subject","Helper","Opponent"]:
        rec[k] = [x for x in rec[k] if x not in GENERIC]

    # 3) trim each field
    for k in ACTANTS:
        if not isinstance(rec.get(k, []), list):
            rec[k] = []
        rec[k] = rec[k][:max_items]

    # 4) if Opponent becomes empty, keep []
    if "Opponent" not in rec:
        rec["Opponent"] = []

    return rec

def trim_chars(text: str, max_chars: int = 3500) -> str:
    return (text or "").strip()[:max_chars]

def deepseek_chat(prompt: str, api_key: str, max_tokens: int = 200, timeout: int = 60) -> str:
    url = f"{BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    return j["choices"][0]["message"]["content"]

def main(
    in_jsonl="dataset.jsonl",
    out_jsonl="actants.jsonl",
    fail_jsonl="actants_failed.jsonl",
    sleep_s=0.2,
):
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY env var")

    done = read_done_ids(out_jsonl)
    print(f"already done: {len(done)}")

    n = 0
    for item in load_jsonl(in_jsonl):
        doc_id = item["doc_id"]
        if doc_id in done:
            continue

        article = trim_chars(item.get("text", ""), max_chars=3500)
        prompt = PROMPT_TEMPLATE.format(article=article)

        parsed = None
        raw = None

        for attempt in range(3):
            try:
                raw = deepseek_chat(prompt, api_key=api_key, max_tokens=220)
                parsed = extract_json_block(raw)
                if isinstance(parsed, dict) and all(k in parsed for k in ACTANTS):
                    break
                parsed = None
            except Exception as e:
                raw = f"ERROR: {type(e).__name__}: {e}"
                parsed = None

            time.sleep(0.6)  # backoff

        if parsed is None:
            append_jsonl(fail_jsonl, {"doc_id": doc_id, "raw": raw})
            rec = {"doc_id": doc_id, **{k: [] for k in ACTANTS}, "_error": "parse_fail"}
        else:
            rec = {"doc_id": doc_id, **postprocess(normalize(parsed))}

        append_jsonl(out_jsonl, rec)

        n += 1
        if n % 10 == 0:
            print(f"processed {n}")

        time.sleep(sleep_s)

    print("done")

if __name__ == "__main__":
    main()
