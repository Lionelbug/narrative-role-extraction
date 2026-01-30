import numpy as np
import pandas as pd
import umap
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# load
doc_ids = np.load("doc_ids.npy", allow_pickle=True)
X = np.load("X_204.npy")  # (N, 204)

# Step5: UMAP -> 2D
reducer = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="cosine",
    random_state=42
)
U = reducer.fit_transform(X)  # (N, 2)

pd.DataFrame({"doc_id": doc_ids, "x": U[:, 0], "y": U[:, 1]}).to_csv(
    "umap_2d.csv", index=False
)

# Step6: hierarchical clustering (Ward) on 2D
Z = linkage(U, method="ward")

# Step6-7: choose k by silhouette
best_k, best_s = None, -1
scores = []

for k in range(2, min(15, len(U)) + 1):
    labels = fcluster(Z, t=k, criterion="maxclust")
    s = silhouette_score(U, labels)  # silhouette on UMAP space
    scores.append((k, s))
    if s > best_s:
        best_k, best_s = k, s

# final labels with best_k
labels = fcluster(Z, t=best_k, criterion="maxclust")

df = pd.DataFrame({
    "doc_id": doc_ids,
    "x": U[:, 0],
    "y": U[:, 1],
    "cluster": labels
})
df.to_csv("clusters.csv", index=False)

print("best_k =", best_k, "best_silhouette =", best_s)
print(pd.DataFrame(scores, columns=["k", "silhouette"]).sort_values("k"))

plt.figure()
plt.scatter(df["x"], df["y"], c=df["cluster"])
plt.xlabel("UMAP-1")
plt.ylabel("UMAP-2")
plt.title("UMAP projection with hierarchical clusters")
plt.tight_layout()
plt.savefig("umap_clusters.png", dpi=200)
plt.close()