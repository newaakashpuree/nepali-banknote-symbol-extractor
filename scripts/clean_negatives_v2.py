#!/usr/bin/env python3
"""Clean negatives2 with calibrated Nepali-similarity threshold.

Calibration: currency-specific queries (us, euro, inr, ...) are assumed
foreign; their similarity distribution to the Nepali set gives the natural
'banknote-look-alike' ceiling. Anything above ceiling + margin is Nepali.
Non-banknote queries are kept unless above the strict Nepali-match level.
Watermark check via tesseract.
"""
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

NEG = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/negatives2"
CLEAN = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hfdata/negatives2_clean"
OUT_JSON = sys.argv[3] if len(sys.argv) > 3 else "/tmp/hfdata/negatives2_clean.json"
REF = np.load("/tmp/hfdata/deep_emb.npz", allow_pickle=False)
E_ref = REF["E"] / (np.linalg.norm(REF["E"], axis=1, keepdims=True) + 1e-9)
os.makedirs(CLEAN, exist_ok=True)

CURRENCY_QUERIES = [
    "us-dollar", "euro", "indian", "chinese", "pakistani", "bangladeshi",
    "japanese", "british", "australian", "canadian", "swiss", "russian",
    "thai", "sri-lankan", "bhutanese", "indonesian", "mexican", "brazilian",
    "south-korean", "vietnamese", "malaysian",
]

m = YOLO("yolov8n.pt")
backbone = torch.nn.Sequential(*list(m.model.model.children())[:10]).eval()
for p in backbone.parameters():
    p.requires_grad_(False)

WM_WORDS = ["alamy", "dreamstime", "shutterstock", "gettyimages", "istockphoto",
            "123rf", "depositphotos", "alamy live news", "getty images", "stock photo",
            "watermark"]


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


files = sorted(glob.glob(os.path.join(NEG, "*.jpg")))
valid = []
for f in files:
    try:
        img = Image.open(f)
        img.verify()
        img = Image.open(f)
        if img.width < 100 or img.height < 100 or os.path.getsize(f) < 8000:
            continue
        valid.append(f)
    except Exception:  # noqa: BLE001
        pass
print(f"{len(valid)}/{len(files)} valid")
E = embed(valid)
E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
SIM = E @ E_ref.T
maxsim = SIM.max(axis=1)

meta = {}
for f, s in zip(valid, maxsim):
    meta[os.path.basename(f)] = float(s)

# calibration: currency-specific files
cur_sims = [meta[b] for b in meta
            if any(c in b for c in CURRENCY_QUERIES)]
cur_sims = np.array(cur_sims)
print("currency-query sims percentiles:",
      np.percentile(cur_sims, [50, 75, 90, 95, 99, 100]).round(4))
ceiling = float(np.percentile(cur_sims, 99))
threshold = ceiling + 0.01
print(f"calibrated ceiling={ceiling:.4f} -> drop above {threshold:.4f}")

kept = {}
for b, s in meta.items():
    f = os.path.join(NEG, b)
    if s > threshold:
        continue  # too Nepali
    try:
        img = Image.open(f).convert("RGB")
        img.thumbnail((1000, 1000))
        img.save("/tmp/wmcheck.png")
        r = subprocess.run(["tesseract", "/tmp/wmcheck.png", "stdout", "-l", "eng", "--psm", "11"],
                           capture_output=True, text=True, timeout=60)
        if any(w in (r.stdout or "").lower() for w in WM_WORDS):
            continue
    except Exception:  # noqa: BLE001
        pass
    shutil.copy(f, os.path.join(CLEAN, b))
    kept[b] = s
with open(OUT_JSON, "w") as f:
    json.dump(kept, f)
print(f"kept={len(kept)} dropped={len(meta)-len(kept)}")
