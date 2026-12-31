#!/usr/bin/env python3
"""Compute rotation-tolerant pairwise distances and cluster images.

Distance(i,j) = min over rotations of [hamming(pHash_i@r, pHash_j@0)
                                       + hamming(pHash_i@0, pHash_j@r)]
              + color-hist intersection counterpart.
Uses chunked numpy; output: condensed distance matrix in npy + cluster ids.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

d = np.load("/tmp/hfdata/desc.npz", allow_pickle=False)
H, C, files = d["H"], d["C"], d["files"]  # (n,8,256), (n,8,64), (n,)
n = len(files)
print("n images:", n)

# pack pHash bits into 4x uint64 words
bits = H.reshape(n * 8, 256).astype(np.uint64)
weights = (1 << np.arange(64, dtype=np.uint64))
packed = np.zeros((n * 8, 4), dtype=np.uint64)
for w in range(4):
    packed[:, w] = (bits[:, w * 64:(w + 1) * 64] * weights).sum(axis=1)
packed = packed.reshape(n, 8, 4)
P0 = packed[:, 0, :]  # (n,4) rotation 0

def hamming_min(i_lo, i_hi):
    """for images in [i_lo, i_hi): min over j of rotation-aligned hamming"""
    A = packed[i_lo:i_hi]  # (m,8,4)
    out = np.zeros((i_hi - i_lo, n), dtype=np.float32)
    for a_i in range(i_hi - i_lo):
        ha = A[a_i]  # (8,4)
        # hamming of ha[r] vs P0[j] for all j
        x = (ha[:, None, :] != P0[None, :, :]).sum(axis=2)  # (8, n)
        # hamming of ha[0] vs packed[j, r]
        x0 = (ha[0][None, :] != packed[:, :, :]).sum(axis=2)  # (n, 8)
        out[a_i] = np.minimum(x.min(axis=0), x0.min(axis=1))
    return out

CHUNK = 200
D = np.zeros((n, n), dtype=np.float32)
for lo in range(0, n, CHUNK):
    hi = min(n, lo + CHUNK)
    D[lo:hi] = hamming_min(lo, hi)
    if lo % 2000 == 0:
        print(f"  {lo}/{n}", flush=True)

# symmetrize (hamming_min already symmetric-ish, but enforce)
D = np.minimum(D, D.T)
np.fill_diagonal(D, 0)
D /= 256.0  # normalize to 0..1

condensed = squareform(D, checks=False)
np.save("/tmp/hfdata/dist.npy", condensed)
print("distance matrix done", D.shape, "mean", D.mean())

# try several thresholds
Z = linkage(condensed, method="average")
for t in [0.10, 0.15, 0.20, 0.25, 0.30]:
    labels = fcluster(Z, t=t, criterion="distance")
    sizes = np.bincount(labels)
    print(f"threshold {t}: {len(sizes)} clusters, biggest={sizes.max()}, "
          f"singletons={(sizes==1).sum()}")
