#!/usr/bin/env python3
"""Train the front/back side classifier from VLM-labeled images."""
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

IMAGES_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/images"
LABELS = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hfdata/labels_side.json"
MODEL_OUT = (sys.argv[3] if len(sys.argv) > 3
             else "/home/z/projects/Nepali-Banknote-Symbol-Extractor/models")
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 8
DEV = "cpu"
CLASSES = ["back", "front"]


class SideDataset(Dataset):
    def __init__(self, items, train):
        self.items = items
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.train:
            k = random.randint(0, 3)
            if k:
                img = img.rotate(90 * k, expand=True)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.15))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.2))
        img = img.resize((128, 128), Image.LANCZOS)
        a = np.asarray(img, dtype=np.float32) / 255.0
        a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        return torch.from_numpy(a.transpose(2, 0, 1)), label


class SideNet(nn.Module):
    """TinyNet — matches nbsx/side.py."""

    def __init__(self, n_cls=2):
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
    with open(LABELS) as f:
        labels = json.load(f)
    items = []
    for fn, lab in labels.items():
        if lab["side"] == "unclear":
            continue
        p = os.path.join(IMAGES_DIR, fn)
        if os.path.exists(p):
            items.append((p, CLASSES.index(lab["side"])))
    print(f"items: {len(items)} front={sum(1 for _, l in items if l == 1)}")
    rng = random.Random(3)
    rng.shuffle(items)
    n_val = max(10, int(len(items) * 0.18))
    val, train = items[:n_val], items[n_val:]
    # oversample minority class in train
    n_f = sum(1 for _, l in train if l == 1)
    n_b = len(train) - n_f
    minority, majority = (1, 0) if n_f < n_b else (0, 1)
    m_items = [it for it in train if it[1] == minority]
    M_items = [it for it in train if it[1] == majority]
    reps = max(1, len(M_items) // len(m_items))
    train = train + m_items * (reps - 1)
    rng.shuffle(train)
    print(f"train={len(train)} val={len(val)}")

    train_dl = DataLoader(SideDataset(train, True), batch_size=48, shuffle=True, num_workers=0)
    val_dl = DataLoader(SideDataset(val, False), batch_size=48, num_workers=0)
    model = SideNet().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2.5e-3, epochs=EPOCHS, steps_per_epoch=max(1, len(train_dl)))
    best = 0.0
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for x, y in train_dl:
            out = model(x)
            loss = F.cross_entropy(out, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(y)
        model.eval()
        correct, n, byc = 0, 0, {0: [0, 0], 1: [0, 0]}
        with torch.no_grad():
            for x, y in val_dl:
                p = model(x).argmax(1)
                correct += int((p == y).sum()); n += len(y)
                for pi, yi in zip(p.tolist(), y.tolist()):
                    byc[yi][0] += int(pi == yi); byc[yi][1] += 1
        acc = correct / n
        print(f"epoch {ep}: loss={tot/len(train):.4f} val_acc={acc:.4f} "
              f"back={byc[0][0]}/{byc[0][1]} front={byc[1][0]}/{byc[1][1]}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(MODEL_OUT, "side_cnn.pt"))
            with open(os.path.join(MODEL_OUT, "side_classes.json"), "w") as f:
                json.dump(CLASSES, f)
    print(f"best {best:.4f}")


if __name__ == "__main__":
    main()
