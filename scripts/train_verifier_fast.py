#!/usr/bin/env python3
"""Train the Stage-1 verifier — FAST version.

Small CNN at 128x128, subsampled+deduplicated Nepali images, PIL
augmentation per epoch (cardinal rotations, flips, jitter). Classes:
nepali / foreign_banknote / non_banknote.
"""
import glob
import hashlib
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance

NEPALI_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/images"
NEG_DIR = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hfdata/negatives2_clean"
MODEL_OUT = (sys.argv[3] if len(sys.argv) > 3
             else "/home/z/projects/Nepali-Banknote-Symbol-Extractor/models")
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 6
NEPALI_CAP = int(sys.argv[5]) if len(sys.argv) > 5 else 3200
IMG = 128
BS = 48
DEV = "cpu"
CLASS_NAMES = ["nepali", "foreign_banknote", "non_banknote"]
CURRENCY_SLUGS = [
    "us-dollar", "euro", "indian", "chinese", "pakistani", "bangladeshi",
    "japanese", "british", "australian", "canadian", "swiss", "russian",
    "thai", "sri-lankan", "bhutanese", "indonesian", "mexican", "brazilian",
    "south-korean", "vietnamese", "malaysian",
]


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def prep(img, train):
    if train:
        k = random.randint(0, 3)
        if k:
            img = img.rotate(90 * k, expand=True)
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.15))
        if random.random() < 0.5:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.2))
    img = img.resize((IMG, IMG), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return a.transpose(2, 0, 1)


class TinyNet(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_cls))

    def forward(self, x):
        return self.head(self.body(x))


def main():
    nepali = sorted(glob.glob(os.path.join(NEPALI_DIR, "*.jpg")))
    seen, uniq = set(), []
    for f in nepali:
        h = md5(f)
        if h not in seen:
            seen.add(h)
            uniq.append(f)
    rng = random.Random(1)
    rng.shuffle(uniq)
    nep = uniq[:NEPALI_CAP]
    negs = sorted(glob.glob(os.path.join(NEG_DIR, "*.jpg")))
    foreign = [f for f in negs if any(c in os.path.basename(f) for c in CURRENCY_SLUGS)]
    nonbank = [f for f in negs if f not in set(foreign)]
    print(f"nepali={len(nep)} (of {len(uniq)} uniq) foreign={len(foreign)} non={len(nonbank)}")

    def split(paths, label, frac=0.15):
        k = max(4, int(len(paths) * frac))
        return (paths[k:], [label] * (len(paths) - k)), (paths[:k], [label] * k)

    (nep_tr, nep_tr_y), (nep_va, nep_va_y) = split(nep, 0)
    (f_tr, f_tr_y), (f_va, f_va_y) = split(foreign, 1)
    (b_tr, b_tr_y), (b_va, b_va_y) = split(nonbank, 2)
    reps_f = max(1, len(nep_tr) // 2 // max(1, len(f_tr)))
    reps_b = max(1, len(nep_tr) // 2 // max(1, len(b_tr)))
    tr_paths = nep_tr + f_tr * reps_f + b_tr * reps_b
    tr_labels = nep_tr_y + f_tr_y * reps_f + b_tr_y * reps_b
    va_paths = nep_va + f_va + b_va
    va_labels = nep_va_y + f_va_y + b_va_y
    print(f"train={len(tr_paths)} val={len(va_paths)}")

    # precompute val tensors once
    Xv, yv = [], []
    for p in va_paths:
        img = Image.open(p).convert("RGB")
        Xv.append(prep(img, False))
    Xv_t = torch.tensor(np.stack(Xv))
    yv_t = torch.tensor(va_labels)

    model = TinyNet(len(CLASS_NAMES)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = (len(tr_paths) + BS - 1) // BS * EPOCHS + 2
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps)
    best = 0.0
    idx = np.arange(len(tr_paths))
    for ep in range(EPOCHS):
        model.train()
        rng.shuffle(idx)
        tot = 0.0
        for i in range(0, len(idx), BS):
            b = idx[i:i + BS]
            xb = []
            for j in b:
                img = Image.open(tr_paths[j]).convert("RGB")
                xb.append(prep(img, True))
            xb = torch.tensor(np.stack(xb))
            yb = torch.tensor([tr_labels[j] for j in b])
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            pv = model(Xv_t).argmax(1)
            acc = (pv == yv_t).float().mean().item()
            byc = {CLASS_NAMES[c]: (int(((pv == yv_t) & (yv_t == c)).sum()),
                                    int((yv_t == c).sum())) for c in range(3)}
        print(f"epoch {ep}: loss={tot/len(idx):.4f} val={acc:.4f} per-class={byc}",
              flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(MODEL_OUT, "verifier_cnn.pt"))
            with open(os.path.join(MODEL_OUT, "verifier_classes.json"), "w") as f:
                json.dump(CLASS_NAMES, f)
    print(f"best={best:.4f}")


if __name__ == "__main__":
    main()
