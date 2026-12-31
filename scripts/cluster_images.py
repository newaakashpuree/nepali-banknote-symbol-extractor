#!/usr/bin/env python3
"""Cluster banknote images by perceptual similarity.

Rotation-tolerant descriptor: 16x16 DCT pHash + 4x4x4 color histogram,
computed at 8 rotations; distance = min over rotation pairs.
Then agglomerative clustering on the rotation-min distance.
"""
import glob
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy.fft import dctn

IMAGES = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/images"
ROTS = [0, 45, 90, 135, 180, 225, 270, 315]


def feats(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((128, 128), Image.LANCZOS)
    hs, cs = [], []
    for r in ROTS:
        rot = img.rotate(r, expand=False)
        small = rot.convert("L").resize((32, 32), Image.LANCZOS)
        a = np.asarray(small, dtype=np.float32)
        d = dctn(a, norm="ortho")
        flat = np.abs(d[:16, :16]).flatten()
        med = np.median(flat[1:])
        hs.append((flat > med).astype(np.float32))
        q = (np.asarray(rot.resize((64, 64)), dtype=np.float32) / 255.0 * 3.999).astype(np.int32)
        idx = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
        h = np.bincount(idx.flatten(), minlength=64).astype(np.float32)
        cs.append(h / h.sum())
    return np.stack(hs), np.stack(cs)


files = sorted(glob.glob(os.path.join(IMAGES, "*.jpg")))
t0 = time.time()
H, C, kept = [], [], []
for i, f in enumerate(files):
    try:
        h, c = feats(f)
    except Exception as e:  # noqa: BLE001
        print("BAD", f, e)
        continue
    H.append(h)
    C.append(c)
    kept.append(os.path.basename(f))
    if (i + 1) % 1000 == 0:
        print(f"  {i+1}/{len(files)} ({time.time()-t0:.0f}s)", flush=True)
H = np.stack(H)
C = np.stack(C)
np.savez_compressed("/tmp/hfdata/desc.npz", H=H, C=C, files=np.array(kept))
print(f"saved {H.shape} descriptors in {time.time()-t0:.0f}s")
