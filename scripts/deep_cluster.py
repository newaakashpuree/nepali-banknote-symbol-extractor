#!/usr/bin/env python3
"""Deep-embed clustering of the dataset.

Images of the same physical note (same serial) form tight clusters.
Uses cosine similarity on the YOLOv8n backbone embeddings, agglomerative
clustering, and reports cluster stats.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

d = np.load("/tmp/hfdata/deep_emb.npz", allow_pickle=False)
E, files = d["E"], d["files"]
E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
n = len(files)
S = E @ E.T
D = 1.0 - S
np.fill_diagonal(D, 0.0)
D = (D + D.T) / 2
D = np.clip(D, 0.0, None)  # kill -1e-7 noise
condensed = squareform(D, checks=False)
Z = linkage(condensed, method="average")
for t in [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]:
    labels = fcluster(Z, t=t, criterion="distance")
    sizes = np.bincount(labels)
    print(f"t={t}: {len(sizes)} clusters, biggest={sizes.max()}, "
          f"singletons={(sizes == 1).sum()}, 2+={int((sizes >= 2).sum())}")
