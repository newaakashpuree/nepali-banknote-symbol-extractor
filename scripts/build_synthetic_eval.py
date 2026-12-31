#!/usr/bin/env python3
"""Build an end-to-end evaluation set with EXACT ground truth.

Serials are pasted onto real note photos (front and back and foreign)
with realistic sizes, inks, rotations and degradation — the same
distribution as training but a held-out generation seed, so the pipeline
can be scored end-to-end: verify -> side -> detect -> OCR -> 6 digits.

Output: eval_images/ + eval.json
"""
import glob
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_synthetic import render_text_line, make_serial_text  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/eval"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 150
BG_NEPALI = "/tmp/hfdata/images"
BG_NEG = "/tmp/hfdata/negatives2_clean"
LABELS = "/tmp/hfdata/labels_side.json"

rng = random.Random(2024)
os.makedirs(os.path.join(OUT, "images"), exist_ok=True)

labels = json.load(open(LABELS))
nepali = sorted(glob.glob(os.path.join(BG_NEPALI, "*.jpg")))
negs = sorted(glob.glob(os.path.join(BG_NEG, "*.jpg")))
fronts = [f for f in nepali if labels.get(os.path.basename(f), {}).get("side") == "front"]
backs = [f for f in nepali if labels.get(os.path.basename(f), {}).get("side") == "back"]
unlabeled = [f for f in nepali if os.path.basename(f) not in labels]
print(f"fronts={len(fronts)} backs={len(backs)} unlabeled={len(unlabeled)} negs={len(negs)}")

meta = []


def paste_serial(img, spots):
    text = make_serial_text(rng)
    w, h = img.size
    frac = rng.choice([0.02, 0.025, 0.03, 0.04, 0.05])
    target_h = max(8, int(h * frac))
    line = render_text_line(text, rng)
    scale = target_h / line.height
    line = line.resize((max(2, int(line.width * scale)),
                        max(2, int(line.height * scale))), Image.LANCZOS)
    placed = []
    for ((ax, ay), side) in spots:
        x = int(w * ax) if side == "l" else int(w * ax) - line.width
        y = int(h * ay)
        if x < 2 or y < 2 or x + line.width >= w - 2 or y + line.height >= h - 2:
            continue
        img.paste(line, (x, y), line)
        placed.append((x, y))
    if not placed:
        return None
    digits = "".join(c for c in text.split()[-1] if c in "०१२३४५६७८९")
    return digits, text


def degrade(img):
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.15))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.2))
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5)))
    if rng.random() < 0.3:
        import io
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(60, 90))
        buf.seek(0)
        img = Image.open(buf).copy()
    return img


def save(img, base, rec):
    img.save(os.path.join(OUT, "images", base + ".jpg"), quality=88)
    meta.append({"file": base + ".jpg", **rec})


# 1) Nepali fronts WITH serial (60%): expect full success path
n1 = int(N * 0.6)
count = 0
tries = 0
while count < n1 and tries < n1 * 3:
    tries += 1
    bg = rng.choice(fronts * 2 + unlabeled) if (fronts and rng.random() < 0.7) else rng.choice(nepali)
    img = Image.open(bg).convert("RGB")
    img.thumbnail((700, 700), Image.LANCZOS)
    spots = [((0.05, 0.08), "l")] if rng.random() < 0.5 else \
            [((0.05, 0.08), "l"), ((0.95, 0.82), "r")]
    r = paste_serial(img, spots)
    if not r:
        continue
    digits, text = r
    angle = rng.choice([0, 0, rng.uniform(-25, 25), rng.uniform(-180, 180),
                        rng.choice([90, 180, 270])])
    if angle:
        img = img.rotate(angle, expand=True, resample=Image.BICUBIC,
                         fillcolor=tuple(rng.randint(120, 210) for _ in range(3)))
    img = degrade(img)
    img.thumbnail((640, 640), Image.LANCZOS)
    save(img, f"front_{count:04d}",
         {"kind": "nepali_front_serial",
          "symbol": digits.translate(str.maketrans("०१२३४५६७८९", "0123456789")),
          "symbol_devanagari": digits,
          "text": text})
    count += 1
print(f"front-with-serial: {count}")

# 2) Nepali BACKS (20%): expect "turn around"
n2 = int(N * 0.2)
count = 0
tries = 0
pool = backs * 3 + [f for f in unlabeled if rng.random() < 0.4] if backs else unlabeled
while count < n2 and tries < n2 * 4 and pool:
    tries += 1
    bg = rng.choice(pool)
    img = Image.open(bg).convert("RGB")
    img.thumbnail((700, 700), Image.LANCZOS)
    angle = rng.choice([0, rng.uniform(-180, 180)])
    if angle:
        img = img.rotate(angle, expand=True, resample=Image.BICUBIC,
                         fillcolor=tuple(rng.randint(120, 210) for _ in range(3)))
    img = degrade(img)
    img.thumbnail((640, 640), Image.LANCZOS)
    save(img, f"back_{count:04d}", {"kind": "nepali_back"})
    count += 1
print(f"backs: {count}")

# 3) Foreign / non-banknote (20%): expect reject
n3 = int(N * 0.2)
for i in range(n3):
    bg = rng.choice(negs)
    img = Image.open(bg).convert("RGB")
    img.thumbnail((700, 700), Image.LANCZOS)
    angle = rng.choice([0, rng.uniform(-180, 180)])
    if angle:
        img = img.rotate(angle, expand=True, resample=Image.BICUBIC,
                         fillcolor=tuple(rng.randint(120, 210) for _ in range(3)))
    img = degrade(img)
    img.thumbnail((640, 640), Image.LANCZOS)
    save(img, f"neg_{i:04d}", {"kind": "negative"})

with open(os.path.join(OUT, "eval.json"), "w") as f:
    json.dump(meta, f, ensure_ascii=False, indent=1)
print(f"total eval: {len(meta)} -> {OUT}")
