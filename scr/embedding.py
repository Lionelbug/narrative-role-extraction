import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD

ACTANTS = ["Sender", "Receiver", "Subject", "Object", "Helper", "Opponent"]

# Step2: E5 embeddings
model = SentenceTransformer("intfloat/e5-large-v2")

def embed_one(doc):
    E = []
    for role in ACTANTS:
        xs = doc.get(role, [])
        text = "; ".join(xs) if xs else ""
        if text == "":
            v = np.zeros(1024)
        else:
            v = model.encode(f"passage: {text}", normalize_embeddings=True)
        E.append(v)
    return np.stack(E)  # (6, 1024)

# load jsonl + embed
doc_ids, X = [], []
with open("actants.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        doc_ids.append(d["doc_id"])
        X.append(embed_one(d))

X = np.stack(X)  # (N, 6, 1024)

# Step3: actant-level SVD (1024 -> 34), role by role
Z_roles = []
for r in range(6):
    svd = TruncatedSVD(n_components=34, random_state=42)
    Z = svd.fit_transform(X[:, r, :])   # (N, 34)
    Z_roles.append(Z)

# Step4: concat -> 204D
X_204 = np.concatenate(Z_roles, axis=1)  # (N, 204)

np.save("doc_ids.npy", np.array(doc_ids))
np.save("X_204.npy", X_204)
print(X_204.shape)  # (N, 204)


