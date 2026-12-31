#!/usr/bin/env python3
"""Train the glyph CNN v4 — digits-only.

Classes: ०१२३४५६७८९ + 'junk' (non-digit patches: letters, note patterns).
At inference, components classified as junk are skipped — prefix letters
and noise drop out naturally, leaving the 6 digits.

Centered glyph crops (dark ink on light background) match inference.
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
NEG = "/tmp/hfdata/negatives2_clean"
MODEL_OUT = (sys.argv[2] if len(sys.argv) > 2
             else "/home/z/projects/Nepali-Banknote-Symbol-Extractor/models")
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
BS = 128
DEV = "cpu"
DIGITS = "०१२३४५६७८९"
CLASSES = list(DIGITS) + ["junk"]


def center_glyph(im: Image.Image, rng):
    a = np.asarray(im, dtype=np.uint8)
    dark = a < 70
    if dark.sum() < 10:
        return im.resize((64, 64), Image.LANCZOS)
    ys, xs = np.nonzero(dark)
    y1, y2 = ys.min(), ys.max() + 1
    x1, x2 = xs.min(), xs.max() + 1
    pad = 6
    y1 = max(0, y1 - pad); x1 = max(0, x1 - pad)
    y2 = min(a.shape[0], y2 + pad); x2 = min(a.shape[1], x2 + pad)
    g = im.crop((x1, y1, x2, y2))
    W = H = 64
    canvas = Image.new("L", (W, H), 255)
    s = min(W * 0.82 / g.width, H * 0.82 / g.height)
    g = g.resize((max(1, int(g.width * s)), max(1, int(g.height * s))), Image.LANCZOS)
    jx = rng.randint(0, W - g.width) if g.width < W else 0
    jy = rng.randint(0, H - g.height) if g.height < H else 0
    canvas.paste(g, (jx, jy))
    return canvas


def load_digits(mapping_dirs, per_class, rng):
    X, y = [], []
    for d in mapping_dirs:
        ch = os.path.basename(d)
        ci = DIGITS.index(ch)
        files = sorted(glob.glob(os.path.join(d, "*.jpg")))
        rng.shuffle(files)
        for f in files[:per_class]:
            im = Image.open(f).convert("L")
            im = center_glyph(im, rng)
            X.append(np.asarray(im.resize((64, 64), Image.LANCZOS), np.float32) / 255.0)
            y.append(ci)
    return X, y


def load_junk(n, rng):
    """Junk = letter glyphs (from the letter dirs) + real note patches +
    paper-texture patches. Everything that is NOT a digit."""
    X, y = [], []
    letter_dirs = [d for d in glob.glob(os.path.join(SYN, "*"))
                   if os.path.isdir(d) and os.path.basename(d) not in DIGITS]
    for _ in range(n // 3):
        d = rng.choice(letter_dirs)
        f = rng.choice(sorted(glob.glob(os.path.join(d, "*.jpg"))))
        im = Image.open(f).convert("L")
        im = center_glyph(im, rng)
        X.append(np.asarray(im.resize((64, 64), Image.LANCZOS), np.float32) / 255.0)
        y.append(10)
    notes = sorted(glob.glob("/tmp/hfdata/images/*.jpg"))
    for _ in range(n // 3):
        img = Image.open(rng.choice(notes)).convert("L")
        if img.width < 100 or img.height < 100:
            continue
        x = rng.randint(0, img.width - 96)
        yy = rng.randint(0, img.height - 96)
        patch = img.crop((x, yy, x + 96, yy + 96))
        if rng.random() < 0.5:
            patch = patch.rotate(rng.uniform(0, 360), expand=False,
                                 fillcolor=rng.randint(140, 230))
        X.append(np.asarray(patch.resize((64, 64), Image.LANCZOS), np.float32) / 255.0)
        y.append(10)
    papers = sorted(glob.glob(os.path.join(NEG, "*.jpg")))
    for _ in range(n // 3):
        if not papers:
            break
        img = Image.open(rng.choice(papers)).convert("L")
        x = rng.randint(0, max(0, img.width - 96))
        yy = rng.randint(0, max(0, img.height - 96))
        patch = img.crop((x, yy, x + 96, yy + 96))
        X.append(np.asarray(patch.resize((64, 64), Image.LANCZOS), np.float32) / 255.0)
        y.append(10)
    return X, y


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


def main():
    rng = random.Random(0)
    digit_dirs = [d for d in sorted(glob.glob(os.path.join(SYN, "*")))
                  if os.path.isdir(d) and os.path.basename(d) in DIGITS]
    Xd, yd = load_digits(digit_dirs, 400, rng)
    Xj, yj = load_junk(4000, rng)
    X = np.stack(Xd + Xj)[:, None]
    y = np.array(yd + yj)
    print("data:", X.shape, "digit samples:", len(Xd))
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
    best = 0
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BS):
            b = perm[i:i + BS]
            out = model(Xt[b])
            loss = F.cross_entropy(out, yt[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            pv = model(Xv)
            acc = (pv.argmax(1) == yv).float().mean().item()
            m = yv < 10
            acc_d = (pv.argmax(1)[m] == yv[m]).float().mean().item()
            # digit-vs-junk discrimination
            is_dig_pred = pv.argmax(1) < 10
            is_dig_true = yv < 10
            acc_dj = (is_dig_pred == is_dig_true).float().mean().item()
        print(f"epoch {ep}: loss={tot/len(Xt):.4f} val={acc:.4f} "
              f"digits={acc_d:.4f} dig-vs-junk={acc_dj:.4f}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(MODEL_OUT, "glyph_cnn.pt"))
            with open(os.path.join(MODEL_OUT, "glyph_classes.json"), "w") as f:
                json.dump(CLASSES, f, ensure_ascii=False)
    print(f"best={best:.4f}")


if __name__ == "__main__":
    main()
