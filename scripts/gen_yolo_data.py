#!/usr/bin/env python3
"""Generate YOLO-format training data for serial-number detection (v2, clean).

Pastes synthetic Devanagari serial lines onto real note photos at plausible
front-side locations, rotates the whole canvas by random angles (0-360),
applies photorealistic augmentation, and writes YOLO labels with boxes
correctly tracked through rotation + final resize.

Negatives: back-side photos, foreign notes, non-banknote photos -> empty labels.
"""
import glob
import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_synthetic import render_text_line, make_serial_text  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/yolo"
N_POS = int(sys.argv[2]) if len(sys.argv) > 2 else 2600
N_NEG = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
BG_NEPALI = "/tmp/hfdata/images"
BG_NEG = "/tmp/hfdata/negatives2_clean"
LABELS = "/tmp/hfdata/labels_side.json"

rng = random.Random(123)

for s in ["train", "val"]:
    os.makedirs(os.path.join(OUT, "images", s), exist_ok=True)
    os.makedirs(os.path.join(OUT, "labels", s), exist_ok=True)


def load_sides():
    try:
        with open(LABELS) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def rotate_with_boxes(img, angle, boxes, fill):
    """Rotate canvas by angle (CCW positive), transform boxes, return (img, boxes)."""
    w, h = img.size
    rad = math.radians(angle)
    c, s = math.cos(rad), math.sin(rad)
    nw = int(round(abs(w * c) + abs(h * s)))
    nh = int(round(abs(w * s) + abs(h * c)))
    img = img.rotate(angle, expand=True, resample=Image.BICUBIC, fillcolor=fill)
    out = []
    for (x1, y1, x2, y2) in boxes:
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
        corners -= np.array([w / 2, h / 2])
        rc = np.array([[c, s], [-s, c]])
        corners = corners @ rc.T
        corners += np.array([nw / 2, nh / 2])
        out.append((corners[:, 0].min(), corners[:, 1].min(),
                    corners[:, 0].max(), corners[:, 1].max()))
    return img, out, (nw, nh)


def resize_with_boxes(img, boxes, max_side=640):
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    out = [(x1 * scale, y1 * scale, x2 * scale, y2 * scale) for (x1, y1, x2, y2) in boxes]
    return img, out


def clip_boxes(boxes, size):
    W, H = size
    return [(max(0, x1), max(0, y1), min(W, x2), min(H, y2)) for (x1, y1, x2, y2) in boxes]


def augment(img):
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.7, 1.25))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.75, 1.3))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.8)))
    if rng.random() < 0.35:
        import io
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(55, 88))
        buf.seek(0)
        img = Image.open(buf).copy()
    return img


def save_pair(img, boxes, base):
    split = "train" if rng.random() < 0.9 else "val"
    img.save(os.path.join(OUT, "images", split, base + ".jpg"), quality=88)
    W, H = img.size
    with open(os.path.join(OUT, "labels", split, base + ".txt"), "w") as f:
        for (x1, y1, x2, y2) in boxes:
            bw, bh = x2 - x1, y2 - y1
            if bw < 3 or bh < 3:
                continue
            f.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                    f"{bw / W:.6f} {bh / H:.6f}\n")


def gen_positive(bg_path, i):
    img = Image.open(bg_path).convert("RGB")
    img.thumbnail((720, 720), Image.LANCZOS)
    w, h = img.size
    text = make_serial_text(rng)
    # realistic serial size: ~2-6% of image height (they are small!)
    frac = rng.choice([0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06])
    target_h = max(8, int(h * frac))
    line = render_text_line(text, rng)
    scale = target_h / line.height
    line = line.resize((max(2, int(line.width * scale)),
                       max(2, int(line.height * scale))), Image.LANCZOS)
    boxes = []
    n_paste = rng.choice([1, 2, 2])
    chosen = [rng.choice([0, 1])] if n_paste == 1 else [0, 1]
    spots = [(0.05, 0.07), (0.95, 0.82)]
    for spot_i in chosen:
        ax, ay = spots[spot_i]
        x = int(w * ax) if spot_i == 0 else int(w * ax) - line.width
        y = int(h * ay)
        if x < 2 or y < 2 or x + line.width >= w - 2 or y + line.height >= h - 2:
            continue
        img.paste(line, (x, y), line)
        pad = max(2, int(0.03 * target_h))
        boxes.append((x - pad, y - pad, x + line.width + pad, y + line.height + pad))
    if not boxes:
        return False
    angle = rng.choice([0, 0, 0, rng.uniform(-30, 30),
                       rng.choice([90, 180, 270]), rng.uniform(-180, 180)])
    fill = tuple(rng.randint(120, 210) for _ in range(3))
    img, boxes, _ = rotate_with_boxes(img, angle, boxes, fill)
    img = augment(img)
    img, boxes = resize_with_boxes(img, clip_boxes(boxes, img.size))
    boxes = clip_boxes(boxes, img.size)
    save_pair(img, boxes, f"pos_{i:06d}")
    return True


def gen_negative(bg_path, i):
    img = Image.open(bg_path).convert("RGB")
    img.thumbnail((720, 720), Image.LANCZOS)
    angle = rng.choice([0, rng.uniform(-180, 180), rng.choice([90, 180, 270])])
    fill = tuple(rng.randint(120, 210) for _ in range(3))
    img, _, _ = rotate_with_boxes(img, angle, [], fill)
    img = augment(img)
    img, _ = resize_with_boxes(img, [])
    save_pair(img, [], f"neg_{i:06d}")
    return True


def main():
    sides = load_sides()
    nepali = sorted(glob.glob(os.path.join(BG_NEPALI, "*.jpg")))
    negs = sorted(glob.glob(os.path.join(BG_NEG, "*.jpg")))
    fronts = [f for f in nepali
              if sides.get(os.path.basename(f), {}).get("side") == "front"]
    unlabeled = [f for f in nepali if os.path.basename(f) not in sides]
    pos_pool = (fronts * 3 + unlabeled) if fronts else nepali
    print(f"fronts={len(fronts)} unlabeled={len(unlabeled)} negs={len(negs)}")
    ok = 0
    for i in range(N_POS):
        if gen_positive(rng.choice(pos_pool), i):
            ok += 1
    print(f"positives: {ok}/{N_POS}")
    ok = 0
    for i in range(N_NEG):
        if gen_negative(rng.choice(negs), i):
            ok += 1
    print(f"negatives: {ok}/{N_NEG}")
    # also: plain unlabeled nepali images as hard negatives (backs likely)
    backs = [f for f in nepali if sides.get(os.path.basename(f), {}).get("side") == "back"]
    for i, f in enumerate(backs[:400]):
        try:
            gen_negative(f, 10000 + i)
        except Exception:  # noqa: BLE001
            pass
    print("done")


if __name__ == "__main__":
    main()
