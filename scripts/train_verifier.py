#!/usr/bin/env python3
"""Train the Stage-1 verifier: is this image a NEPALI banknote?

Classes:
  0 nepali          - all 8000 dataset images (by construction)
  1 foreign_banknote- negatives collected via currency-specific queries
  2 non_banknote    - negatives from paper/texture/object queries

Model: small ResNet-ish CNN, 224x224 RGB, orientation-robust via
cardinal-rotation augmentation. Runs on CPU.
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
from torch.utils.data import DataLoader, Dataset

NEPALI_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/images"
NEG_DIR = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hfdata/negatives2_clean"
NEG_META = "/tmp/hfdata/negatives2_clean.json"
MODEL_OUT = (sys.argv[3] if len(sys.argv) > 3
             else "/home/z/projects/Nepali-Banknote-Symbol-Extractor/models")
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 12
DEV = "cpu"

CURRENCY_SLUGS = [
    "us-dollar", "euro", "indian", "chinese", "pakistani", "bangladeshi",
    "japanese", "british", "australian", "canadian", "swiss", "russian",
    "thai", "sri-lankan", "bhutanese", "indonesian", "mexican", "brazilian",
    "south-korean", "vietnamese", "malaysian",
]
CLASS_NAMES = ["nepali", "foreign_banknote", "non_banknote"]

# deduplicate byte-identical Nepali images to avoid train/val leakage
import hashlib  # noqa: E402


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


class ImgDataset(Dataset):
    def __init__(self, items, train=True):
        self.items = items
        self.train = train
        self.rng = random.Random(0)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        # random-ish orientation robustness
        if self.train:
            k = random.randint(0, 3)
            if k:
                img = img.rotate(90 * k, expand=True)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            # color jitter
            img = ImageEnhanceHelper.jitter(img)
        img = img.resize((224, 224), Image.LANCZOS)
        a = np.asarray(img, dtype=np.float32) / 255.0
        a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        return torch.from_numpy(a.transpose(2, 0, 1)), label


class ImageEnhanceHelper:
    @staticmethod
    def jitter(img):
        from PIL import ImageEnhance
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.2))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.25))
        img = ImageEnhance.Color(img).enhance(random.uniform(0.8, 1.2))
        return img


class VerifyNet(nn.Module):
    def __init__(self, n_cls=3):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(),
                nn.MaxPool2d(2))
        self.body = nn.Sequential(block(3, 32), block(32, 64), block(64, 128),
                                 block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(256, 128), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(128, n_cls))

    def forward(self, x):
        return self.head(self.body(x))


def main():
    nepali = sorted(glob.glob(os.path.join(NEPALI_DIR, "*.jpg")))
    # dedup by md5 (dataset contains byte-identical duplicates)
    seen, uniq = set(), []
    for f in nepali:
        h = md5(f)
        if h not in seen:
            seen.add(h)
            uniq.append(f)
    print(f"nepali: {len(nepali)} -> unique {len(uniq)}")
    with open(NEG_META) as f:
        meta = json.load(f)
    negs = sorted(glob.glob(os.path.join(NEG_DIR, "*.jpg")))
    foreign, nonbank = [], []
    for f in negs:
        slug = os.path.basename(f).split("--")[0]
        if any(c in slug for c in CURRENCY_SLUGS):
            foreign.append(f)
        else:
            nonbank.append(f)
    print(f"foreign={len(foreign)} non_banknote={len(nonbank)}")

    # hold out for validation
    rng = random.Random(1)
    items_all = ([(f, 0) for f in uniq] + [(f, 1) for f in foreign]
                 + [(f, 2) for f in nonbank])
    # stratified val split
    by_class = {0: [], 1: [], 2: []}
    for it in items_all:
        by_class[it[1]].append(it)
    val_items, train_items = [], []
    for c, lst in by_class.items():
        rng.shuffle(lst)
        n_val = max(8, int(len(lst) * 0.15))
        val_items += lst[:n_val]
        train_items += lst[n_val:]
    # balance classes by oversampling negatives
    n_nep = sum(1 for _, l in train_items if l == 0)
    for c, target in [(1, min(len(by_class[1]), n_nep // 3)), (2, min(len(by_class[2]), n_nep // 3))]:
        pool = [it for it in train_items if it[1] == c]
        if not pool:
            continue
        reps = max(1, target // len(pool))
        train_items += pool * (reps - 1)
        extra = target - reps * len(pool)
        train_items += pool[:max(0, extra)]
    rng.shuffle(train_items)
    print(f"train={len(train_items)} val={len(val_items)}")

    train_dl = DataLoader(ImgDataset(train_items, True), batch_size=32, shuffle=True,
                          num_workers=0)
    val_dl = DataLoader(ImgDataset(val_items, False), batch_size=32, num_workers=0)
    model = VerifyNet().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=3e-3, epochs=EPOCHS, steps_per_epoch=len(train_dl))
    best = 0.0
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for x, y in train_dl:
            out = model(x)
            loss = F.cross_entropy(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
        model.eval()
        correct, n, byc = 0, 0, {0: [0, 0], 1: [0, 0], 2: [0, 0]}
        with torch.no_grad():
            for x, y in val_dl:
                p = model(x).argmax(1)
                correct += int((p == y).sum())
                n += len(y)
                for pi, yi in zip(p.tolist(), y.tolist()):
                    byc[yi][0] += int(pi == yi)
                    byc[yi][1] += 1
        acc = correct / n
        per = {CLASS_NAMES[c]: f"{byc[c][0]}/{byc[c][1]}" for c in byc}
        print(f"epoch {ep}: loss={tot/len(train_items):.4f} val_acc={acc:.4f} {per}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(MODEL_OUT, "verifier_cnn.pt"))
    with open(os.path.join(MODEL_OUT, "verifier_classes.json"), "w") as f:
        json.dump(CLASS_NAMES, f)
    print(f"best val acc {best:.4f}; saved verifier_cnn.pt")


if __name__ == "__main__":
    main()
