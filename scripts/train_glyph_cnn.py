#!/usr/bin/env python3
"""Train a small CNN on synthetic Devanagari glyphs (digits + prefix letters).

Model: 4 conv blocks -> 128-d -> classes (10 digits + 45 letters).
Input: 64x64 grayscale. CPU-friendly (fits in minutes).
Saves to models/glyph_cnn.pt with class list in models/glyph_classes.json.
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
MODEL_OUT = (sys.argv[2] if len(sys.argv) > 2
             else "/home/z/projects/Nepali-Banknote-Symbol-Extractor/models")
os.makedirs(MODEL_OUT, exist_ok=True)
DEV = "cpu"
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
BS = 128


class GlyphNet(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4, 256), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(256, n_cls))

    def forward(self, x):
        return self.head(self.features(x))


def load_images(class_dirs, rng, per_class_train, per_class_val):
    X, y, names = [], [], []
    for ci, d in enumerate(sorted(class_dirs)):
        files = sorted(glob.glob(os.path.join(d, "*.jpg")))
        rng.shuffle(files)
        for f in files[: per_class_train + per_class_val]:
            try:
                im = Image.open(f).convert("L")
                # center-crop to the glyph area: images are 96x96 with glyph
                im = im.resize((64, 64), Image.LANCZOS)
                X.append(np.asarray(im, dtype=np.float32) / 255.0)
                y.append(ci)
                names.append(os.path.basename(f))
            except Exception:  # noqa: BLE001
                pass
    return (np.stack(X)[:, None, :, :], np.array(y), names)


def main():
    class_dirs = sorted(glob.glob(os.path.join(SYN, "*")))
    class_dirs = [d for d in class_dirs if os.path.isdir(d)]
    classes = [os.path.basename(d) for d in class_dirs]
    print(len(classes), "classes:", classes)
    rng = random.Random(0)
    X, y, names = load_images(class_dirs, rng, 240, 60)
    print("data:", X.shape, y.shape)
    n = len(X)
    idx = rng.sample(range(n), n)
    n_val = int(n * 0.1)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    Xt, yt = torch.tensor(X[tr_idx]), torch.tensor(y[tr_idx])
    Xv, yv = torch.tensor(X[val_idx]), torch.tensor(y[val_idx])
    model = GlyphNet(len(classes)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=None,
                                                 epochs=EPOCHS, steps_per_epoch=max(1, len(Xt) // BS))
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BS):
            b = perm[i:i + BS]
            out = model(Xt[b])
            loss = F.cross_entropy(out, yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xv).argmax(1)
            acc = (pv == yv).float().mean().item()
        print(f"epoch {ep}: train_loss={tot/len(Xt):.4f} val_acc={acc:.4f}", flush=True)
    # save
    torch.save(model.state_dict(), os.path.join(MODEL_OUT, "glyph_cnn.pt"))
    with open(os.path.join(MODEL_OUT, "glyph_classes.json"), "w") as f:
        json.dump(classes, f, ensure_ascii=False)
    print("saved model + classes")


if __name__ == "__main__":
    main()
