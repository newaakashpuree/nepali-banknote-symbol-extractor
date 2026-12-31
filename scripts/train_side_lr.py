#!/usr/bin/env python3
"""Retrain the side (front/back) logistic regression.

Input:
  deep_emb.npz     backbone embeddings (from embed_images.py)
  labels_side.json VLM side labels (from label_sides.py / relabel_sides_v2.py)

Output:
  models/side_lr.json — the plain-JSON weights used by nbsx/side.py
  (class 1 = front). Inference itself needs no scikit-learn; it is only
  used here for training.

Note: a different split/seed produces slightly different weights than
the shipped side_lr.json (whose SHA-256 is in models/README.md) — that
is expected; the shipped weights remain the reference.
"""
import json
import os
import sys

import numpy as np

EMB = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/deep_emb.npz"
LABELS = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hfdata/labels_side.json"
MODEL_OUT = (sys.argv[3] if len(sys.argv) > 3
             else "/home/z/projects/Nepali-Banknote-Symbol-Extractor/models")


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    d = np.load(EMB, allow_pickle=False)
    E, files = d["E"], d["files"]
    labels = json.load(open(LABELS))
    X, y = [], []
    for e, fn in zip(E, files):
        lab = labels.get(str(fn), {}).get("side")
        if lab in ("front", "back"):
            X.append(e)
            y.append(1 if lab == "front" else 0)
    X = np.stack(X)
    y = np.array(y)
    print(f"{len(y)} labeled images "
          f"(front={int(y.sum())}, back={int((1 - y).sum())})")

    Xtr, Xva, ytr, yva = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    print(f"val accuracy: {clf.score(Xva, yva):.3f}")

    out = os.path.join(MODEL_OUT, "side_lr.json")
    with open(out, "w") as f:
        json.dump({"classes": [0, 1],
                   "coef": clf.coef_[0].astype(np.float64).tolist(),
                   "intercept": float(clf.intercept_[0])}, f)
    print("wrote", out)


if __name__ == "__main__":
    main()
