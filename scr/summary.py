import json
import pandas as pd
from collections import Counter

ACTANTS = ["Sender", "Receiver", "Subject", "Object", "Helper", "Opponent"]

def norm_id(x):
    x = str(x).strip()
    if x.isdigit():
        return x.zfill(6)   # 000855
    return x

# 1) load clusters
dfc = pd.read_csv("./res/clusters.csv")  # doc_id, x, y, cluster

# 2) load actants
rows = []
with open("./corpus/actants.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        row = {"doc_id": d["doc_id"]}
        for a in ACTANTS:
            row[a] = d.get(a, [])
        rows.append(row)
dfa = pd.DataFrame(rows)

dfc["doc_id"] = dfc["doc_id"].apply(norm_id)
dfa["doc_id"] = dfa["doc_id"].apply(norm_id)

# 3) merge
df = dfc.merge(dfa, on="doc_id", how="left")

# helper for md
def fmt_list(xs):
    if not isinstance(xs, list) or len(xs) == 0:
        return "[]"
    return "[" + ", ".join(str(x) for x in xs) + "]"

# 4) summarize per cluster + build md
summary = []
md_lines = []
md_lines.append("# Représentants par cluster (actants)\n\n")

for c, g in df.groupby("cluster"):
    n = len(g)

    def topk(role, k=8):
        items = []
        for xs in g[role].dropna():
            if isinstance(xs, list):
                items.extend(xs)
        return [w for w, _ in Counter(items).most_common(k)]

    # pick representative docs: closest to cluster centroid in UMAP space
    cx, cy = g["x"].mean(), g["y"].mean()
    reps = (
        g.assign(d=(g["x"] - cx) ** 2 + (g["y"] - cy) ** 2)
        .sort_values("d")["doc_id"]
        .head(5)
        .tolist()
    )

    # csv summary
    summary.append({
        "cluster": c,
        "n_docs": n,
        "top_sender": ", ".join(topk("Sender", 6)),
        "top_subject": ", ".join(topk("Subject", 6)),
        "top_object": ", ".join(topk("Object", 8)),
        "top_helper": ", ".join(topk("Helper", 6)),
        "top_opponent": ", ".join(topk("Opponent", 6)),
        "representative_doc_ids": ", ".join(reps),
    })

    # md output for this cluster
    md_lines.append(f"## Cluster {c} (n={n})\n\n")
    for doc_id in reps:
        row = g[g["doc_id"] == doc_id]
        if row.empty:
            md_lines.append(f"### Doc {doc_id}\n\n_Not found in merged table._\n\n")
            continue

        row = row.iloc[0]
        md_lines.append(f"### Doc {doc_id}\n\n")
        for role in ACTANTS:
            md_lines.append(f"- **{role}**: {fmt_list(row.get(role, []))}\n")
        md_lines.append("\n")

# save outputs
pd.DataFrame(summary).sort_values("cluster").to_csv("./res/cluster_summary.csv", index=False)
with open("./res/clusters_representatives.md", "w", encoding="utf-8") as f:
    f.write("".join(md_lines))

print("saved: cluster_summary.csv")
print("saved: clusters_representatives.md")
