#!/usr/bin/env python3
"""Train the glyph CNN v5 — CLEAN renders.

Training images are rendered exactly like the inference-time
normalization: dark glyph centered on a white 64x64 canvas, with mild
augmentation (rotation, blur, contrast, slight translation). Junk
class = note patches + paper textures + letter glyphs (rendered the
same clean way), teaching the model what non-digits look like.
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
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_synthetic import PREFIX_LETTERS  # noqa: E402

FONT_PATH = "/tmp/NotoSansDevanagari.ttf"
MODEL_OUT = (sys.argv[1] if len(sys.argv) > 1
             else "/home/z/projects/Nepali-Banknote-Symbol-Extractor/models")
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
PER_CLASS = int(sys.argv[3]) if len(sys.argv) > 3 else 600
N_JUNK = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
BS = 128
DEV = "cpu"
DIGITS = "०१२३४५६७८९"
CLASSES = list(DIGITS) + ["junk"]


def render_clean(char, rng):
    """Render one character, dark ink, mild augmentation, on a canvas with
    mild background noise (matches binarized inference crops)."""
    size = rng.choice([44, 52, 60, 70])
    font = ImageFont.truetype(FONT_PATH, size)
    tmp = ImageDraw.Draw(Image.new("L", (10, 10)))
    bb = tmp.textbbox((0, 0), char, font=font)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    img = Image.new("L", (96, 96), 255)
    d = ImageDraw.Draw(img)
    # random ink darkness
    ink = rng.randint(0, 90)
    x = rng.randint(4, max(4, 92 - w))
    y = rng.randint(4, max(4, 92 - h))
    d.text((x - bb[0], y - bb[1]), char, font=font, fill=ink)
    # mild augmentation
    if rng.random() < 0.7:
        ang = rng.uniform(-8, 8)
        img = img.rotate(ang, resample=Image.BICUBIC, fillcolor=255)
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.4:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.1))
    # center on final canvas
    a = np.asarray(img)
    dark = a < 200
    if dark.sum() > 5:
        ys, xs = np.nonzero(dark)
        y1, y2 = max(0, ys.min() - 3), min(96, ys.max() + 4)
        x1, x2 = max(0, xs.min() - 3), min(96, xs.max() + 4)
        g = img.crop((x1, y1, x2, y2))
    else:
        g = img
    canvas = Image.new("L", (64, 64), 255)
    s = min(64 * 0.82 / g.width, 64 * 0.82 / g.height)
    g = g.resize((max(1, int(g.width * s)), max(1, int(g.height * s))), Image.LANCZOS)
    jx = rng.randint(0, 64 - g.width) if g.width < 64 else 0
    jy = rng.randint(0, 64 - g.height) if g.height < 64 else 0
    canvas.paste(g, (jx, jy))
    # add background speckle/noise like real binarized crops
    if rng.random() < 0.65:
        arr = np.asarray(canvas, np.float32)
        # sparse dark specks + blotchy texture
        noise = np.random.normal(0, rng.choice([8, 16, 26]), arr.shape)
        speck = (np.random.random(arr.shape) < rng.choice([0.01, 0.03, 0.08]))
        arr = np.clip(arr + noise, 0, 255)
        arr[speck] = rng.randint(40, 160)
        canvas = Image.fromarray(arr.astype(np.uint8))
    return canvas


def junk_note_patch(rng):
    notes = sorted(glob.glob("/tmp/hfdata/images/*.jpg"))
    img = Image.open(rng.choice(notes)).convert("L")
    if img.width < 100 or img.height < 100:
        return None
    x = rng.randint(0, img.width - 96)
    y = rng.randint(0, img.height - 96)
    patch = img.crop((x, y, x + 96, y + 96))
    if rng.random() < 0.5:
        patch = patch.rotate(rng.uniform(0, 360), expand=False,
                             fillcolor=rng.randint(150, 230))
    return patch


def junk_paper_patch(rng):
    papers = sorted(glob.glob("/tmp/hfdata/negatives2_clean/*.jpg"))
    if not papers:
        return None
    img = Image.open(rng.choice(papers)).convert("L")
    x = rng.randint(0, max(0, img.width - 96))
    y = rng.randint(0, max(0, img.height - 96))
    patch = img.crop((x, y, x + 96, y + 96))
    if rng.random() < 0.4:
        patch = patch.rotate(rng.uniform(0, 360), expand=False,
                             fillcolor=rng.randint(150, 230))
    return patch


class GlyphNet(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, ,3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4, 256), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(256, n_cls))

    def forward(self, x):
        return self.head(self.features(x))


def main():
    rng = random.Random(0)
    X, y = [], []
    for ci, ch in enumerate(DIGITS):
        for _ in range(PER_CLASS):
            X.append(np.asarray(render_clean(ch, rng), np.float32) / 255.0)
            y.append(ci)
    # junk: 1/3 letters, 1/3 note patches, 1/3 paper patches
    for _ in range(N_JUNK // 3):
        ch = rng.choice(PREFIX_LETTERS)
        X.append(np.asarray(render_clean(ch, rng), np.float32) / 255.0)
        y.append(10)
    for _ in range(N_JUNK // 3):
        p = junk_note_patch(rng)
        if p is not None:
            X.append(np.asarray(p.resize((64, 64), Image.LANCZOS), np.float32) / 255.0)
            y.append(10)
    for _ in range(N_JUNK // 3):
        p = junk_paper_patch(rng)
        if p is not None:
            X.append(np.asarray(p.resize((64, 64), Image.LANCZOS), np.float32) / 255.0)
            y.append(10)
    X = np.stack(X)[:, None]
    y = np.array(y)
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
        print(f"epoch {ep}: loss={tot/len(Xt):.4f} val={acc:.4f} digits={acc_d:.4f}",
              flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(MODEL_OUT, "glyph_cnn.pt"))
            with open(os.path.join(MODEL_OUT, "glyph_classes.json"), "w") as f:
                json.dump(CLASSES, f, ensure_ascii=False)
    print(f"best={best:.4f}")


if __name__ == "__main__":
    main()
