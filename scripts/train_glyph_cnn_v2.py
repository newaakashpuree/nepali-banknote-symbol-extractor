#!/usr/bin/env python3
"""Train the glyph CNN v2 — merged classes.

Classes: ०१२३४५६७८९ + 'letter' (all Devanagari prefix letters merged)
+ 'junk' (random non-glyph patches from note backgrounds).

12 classes train much faster and more accurately than 52; the product
only needs digits, and letters only need to be recognized AS letters.
"""
import glob
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

SYN = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/synthetic/glyphs"
BG = "/tmp/hfdata/images"
MODEL_OUT = (sys.argv[2] if len(sys.argv) > 2
             else "/home/z/projects/Nepali-Banknote-Symbol-Extractor/models")
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
BS = 128
DEV = "cpu"
DIGITS = "०१२३४५६७८९"
CLASSES = list(DIGITS) + ["letter", "junk"]


class GlyphNet(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4, 256), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(256, n_cls))

    def forward(self, x):
        return self.head(self.features(x))


def load_class_dirs():
    dirs = sorted(d for d in glob.glob(os.path.join(SYN, "*")) if os.path.isdir(d))
    mapping = {}
    for d in dirs:
        ch = os.path.basename(d)
        if ch in DIGITS:
            mapping[d] = DIGITS.index(ch)
        else:
            mapping[d] = 10  # letter
    return mapping


def center_glyph(im: Image.Image, rng) -> Image.Image:
    """Auto-crop the pasted dark glyph in a 96x96 synthetic image and
    center it on a square canvas (matches inference-time crops)."""
    a = np.asarray(im, dtype=np.uint8)
    dark = a < 70  # pasted ink is much darker than backgrounds
    if dark.sum() < 10:
        return im.resize((64, 64), Image.LANCZOS)
    ys, xs = np.nonzero(dark)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = 6
    y1 = max(0, y1 - pad); x1 = max(0, x1 - pad)
    y2 = min(a.shape[0], y2 + pad); x2 = min(a.shape[1], x2 + pad)
    g = im.crop((x1, y1, x2, y2))
    # small jitter for translation tolerance
    W = H = 64
    canvas = Image.new("L", (W, H), int(np.percentile(a, 90)))
    s = min(W * 0.8 / g.width, H * 0.8 / g.height)
    g = g.resize((max(1, int(g.width * s)), max(1, int(g.height * s))), Image.LANCZOS)
    jx = rng.randint(0, W - g.width) if g.width < W else 0
    jy = rng.randint(0, H - g.height) if g.height < H else 0
    canvas.paste(g, (jx, jy))
    return canvas


def load_all(mapping, per_class, rng):
    X, y = [], []
    for d, ci in mapping.items():
        files = sorted(glob.glob(os.path.join(d, "*.jpg")))
        rng.shuffle(files)
        for f in files[:per_class]:
            im = Image.open(f).convert("L")
            im = center_glyph(im, rng)
            X.append(np.asarray(im.resize((64, 64), Image.LANCZOS), np.float32) / 255.0)
            y.append(ci)
    # junk patches: random crops from real note images
    bgs = sorted(glob.glob(os.path.join(BG, "*.jpg")))
    n_junk = per_class * 2
    for _ in range(n_junk):
        f = rng.choice(bgs)
        img = Image.open(f).convert("L")
        if img.width < 100 or img.height < 100:
            continue
        x = rng.randint(0, img.width - 96)
        yy = rng.randint(0, img.height - 96)
        patch = img.crop((x, yy, x + 96, yy + 96))
        if rng.random() < 0.5:
            patch = patch.rotate(rng.uniform(0, 360), expand=False,
                                 fillcolor=rng.randint(100, 220))
        X.append(np.asarray(patch.resize((64, 64), Image.LANCZOS), np.float32) / 255.0)
        y.append(11)  # junk
    return np.stack(X)[:, None], np.array(y)


def main():
    mapping = load_class_dirs()
    print(f"{len(mapping)} source dirs -> {len(CLASSES)} classes")
    rng = random.Random(0)
    X, y = load_all(mapping, 300, rng)
    print("data:", X.shape)
    n = len(X)
    idx = rng.sample(range(n), n)
    n_val = int(n * 0.1)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    Xt = torch.tensor(X[tr_idx]); yt = torch.tensor(y[tr_idx])
    Xv = torch.tensor(X[val_idx]); yv = torch.tensor(y[val_idx])
    model = GlyphNet(len(CLASSES)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = (len(Xt) + BS - 1) // BS * EPOCHS + 2
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps)
    # up-weight digit classes: they carry the actual product requirement
    w = torch.ones(len(CLASSES))
    w[:10] = 2.0
    w[10] = 0.8  # letters
    w[11] = 1.0  # junk
    best = 0
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BS):
            b = perm[i:i + BS]
            out = model(Xt[b])
            loss = F.cross_entropy(out, yt[b], weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            pv = model(Xv)
            acc = (pv.argmax(1) == yv).float().mean().item()
            # digits-only accuracy
            m = yv < 10
            acc_d = (pv.argmax(1)[m] == yv[m]).float().mean().item()
        print(f"epoch {ep}: loss={tot/len(Xt):.4f} val_acc={acc:.4f} digits_acc={acc_d:.4f}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(MODEL_OUT, "glyph_cnn.pt"))
            with open(os.path.join(MODEL_OUT, "glyph_classes.json"), "w") as f:
                json.dump(CLASSES, f, ensure_ascii=False)
    print(f"best {best:.4f}")


if __name__ == "__main__":
    main()
