#!/usr/bin/env python3
"""Clean collected negatives WITHOUT the VLM.

1. Embedding filter: drop images too similar to any Nepali dataset image
   (they are mislabeled Nepali notes).
2. Watermark filter: tesseract eng detects stock-photo watermark words.
3. Basic validity: size, aspect, decodability.
"""
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

NEG = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/negatives"
CLEAN = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hfdata/negatives_clean"
REF = np.load("/tmp/hfdata/deep_emb.npz", allow_pickle=False)
E_ref = REF["E"] / (np.linalg.norm(REF["E"], axis=1, keepdims=True) + 1e-9)
os.makedirs(CLEAN, exist_ok=True)

m = YOLO("yolov8n.pt")
backbone = torch.nn.Sequential(*list(m.model.model.children())[:10]).eval()
for p in backbone.parameters():
    p.requires_grad_(False)

WM_WORDS = ["alamy", "dreamstime", "shutterstock", "gettyimages",
             "istockphoto", "stock", "watermark", "123rf", "depositphotos",
             "getty images", "alamy live news"]


def prep(img):
    x = img.resize((256, 256), Image.LANCZOS)
    a = np.asarray(x, dtype=np.float32) / 255.0
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return a.transpose(2, 0, 1)


def embed(paths):
    out = []
    with torch.no_grad():
        for f in paths:
            img = Image.open(f).convert("RGB")
            acc = torch.zeros(256)
            for r in range(4):
                x = torch.from_numpy(prep(img.rotate(90 * r, expand=False)))[None]
                acc += torch.nn.functional.adaptive_avg_pool2d(backbone(x), 1).flatten(1)[0]
            out.append((acc / 4).numpy())
    return np.stack(out)


files = sorted(glob.glob(os.path.join(NEG, "*")))
valid = []
for f in files:
    try:
        img = Image.open(f)
        img.verify()
        img = Image.open(f)
        if img.width < 100 or img.height < 100:
            continue
        # skip tiny files (icons/errors)
        if os.path.getsize(f) < 8000:
            continue
        valid.append(f)
    except Exception:  # noqa: BLE001
        pass
print(f"{len(valid)}/{len(files)} valid")
E = embed(valid)
E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
SIM = E @ E_ref.T
maxsim = SIM.max(axis=1)
print("max-sim-to-Nepali percentiles:", np.percentile(maxsim, [10, 25, 50, 75, 90, 100]).round(3))

kept, dropped_nepali, dropped_wm = 0, 0, 0
for f, s in zip(valid, maxsim):
    name = os.path.basename(f)
    if s > 0.90:
        dropped_nepali += 1
        continue
    # watermark check
    try:
        img = Image.open(f).convert("RGB")
        img.thumbnail((1000, 1000))
        img.save("/tmp/wmcheck.png")
        r = subprocess.run(["tesseract", "/tmp/wmcheck.png", "stdout", "-l", "eng", "--psm", "11"],
                           capture_output=True, text=True, timeout=60)
        txt = r.stdout.lower()
        if any(w in txt for w in WM_WORDS):
            dropped_wm += 1
            continue
    except Exception:  # noqa: BLE001
        pass
    shutil.copy(f, os.path.join(CLEAN, name))
    kept += 1
print(f"kept={kept} dropped_nepali={dropped_nepali} dropped_watermark={dropped_wm}")
# save sim for inspection of the ones we dropped
np.save("/tmp/hfdata/neg_maxsim.npy", maxsim)
