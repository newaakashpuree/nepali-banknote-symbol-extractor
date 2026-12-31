#!/usr/bin/env python3
"""Generate YOLO data for DIGIT-LEVEL detection (11 classes).

Serial lines are rendered glyph-by-glyph onto real note backgrounds,
with a per-glyph YOLO box. Class 0-9 = Devanagari digits, class 10 = any
prefix letter. This replaces binarize+segment OCR with direct detection.
"""
import glob
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/tmp/NotoSansDevanagari.ttf"
DEV_DIGITS = "०१२३४५६७८९"
PREFIX_LETTERS = ("क ख ग घ ङ च छ ज झ ट ठ ड ढ ण त थ द ध न प फ ब भ म य र ल व श ष स ह "
                  "अ आ इ ई उ ऊ ए ऐ ओ औ").split()
CLASSES = list(DEV_DIGITS) + ["letter"]

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/yolo_digits"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
BG_NEPALI = "/tmp/hfdata/images"
BG_NEG = "/tmp/hfdata/negatives2_clean"

rng = random.Random(777)
for s in ("train", "val"):
    os.makedirs(os.path.join(OUT, "images", s), exist_ok=True)
    os.makedirs(os.path.join(OUT, "labels", s), exist_ok=True)


def load_fonts():
    return [ImageFont.truetype(FONT_PATH, s) for s in (34, 42, 50, 58, 66, 74)]


FONTS = load_fonts()


def render_glyph(ch, font, ink):
    tmp = ImageDraw.Draw(Image.new("L", (10, 10)))
    bb = tmp.textbbox((0, 0), ch, font=font)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    img = Image.new("RGBA", (w + 6, h + 6), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.text((3 - bb[0], 3 - bb[1]), ch, font=font, fill=ink + (255,))
    return img


def paste_serial_glyphs(img, spot):
    """Paste a serial as individual glyphs; return per-glyph boxes."""
    w, h = img.size
    target_h = max(10, int(h * rng.choice([0.025, 0.03, 0.035, 0.04, 0.05])))
    font = rng.choice(FONTS)
    ink = rng.choice([(20, 20, 30), (60, 10, 15), (25, 25, 25), (90, 20, 25),
                      (15, 15, 15), (70, 60, 60)])
    n_prefix = rng.choice([0, 1, 1, 2, 2, 3])
    chars = [rng.choice(PREFIX_LETTERS) for _ in range(n_prefix)]
    chars += [rng.choice(DEV_DIGITS) for _ in range(6)]
    # measure total width with a consistent size
    glyphs = []
    total_w = 0
    max_h = 0
    for ch in chars:
        g = render_glyph(ch, font, ink)
        scale = target_h / g.height
        g = g.resize((max(2, int(g.width * scale)), target_h), Image.LANCZOS)
        glyphs.append((ch, g))
        total_w += g.width + rng.randint(0, 3)
        max_h = max(max_h, g.height)
    ax, ay = spot
    x = int(w * ax) if ax < 0.5 else int(w * ax) - total_w
    y = int(h * ay)
    if x < 2 or y < 2 or x + total_w >= w - 2 or y + max_h >= h - 2:
        return None
    boxes = []
    for ch, g in glyphs:
        img.paste(g, (x, y), g)
        boxes.append((x, y, x + g.width, y + g.height,
                     DEV_DIGITS.index(ch) if ch in DEV_DIGITS else 10))
        x += g.width + rng.randint(0, 3)
    return boxes


def augment(img):
    from PIL import ImageEnhance, ImageFilter
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.2))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.25))
    if rng.random() < 0.55:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.6)))
    if rng.random() < 0.3:
        import io
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(60, 90))
        buf.seek(0)
        img = Image.open(buf).copy()
    return img


def rotate_with_boxes(img, angle, boxes, fill):
    w, h = img.size
    rad = np.deg2rad(angle)
    c, s = np.cos(rad), np.sin(rad)
    nw = int(round(abs(w * c) + abs(h * s)))
    nh = int(round(abs(w * s) + abs(h * c)))
    img = img.rotate(angle, expand=True, resample=Image.BICUBIC, fillcolor=fill)
    out = []
    for (x1, y1, x2, y2, cls) in boxes:
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)
        corners -= [w / 2, h / 2]
        rc = np.array([[c, s], [-s, c]])
        corners = corners @ rc.T + [nw / 2, nh / 2]
        out.append((corners[:, 0].min(), corners[:, 1].min(),
                    corners[:, 0].max(), corners[:, 1].max(), cls))
    return img, out, (nw, nh)


def main():
    nepali = sorted(glob.glob(os.path.join(BG_NEPALI, "*.jpg")))
    negs = sorted(glob.glob(os.path.join(BG_NEG, "*.jpg")))
    count = 0
    for i in range(N):
        bg = rng.choice(nepali)
        try:
            img = Image.open(bg).convert("RGB")
        except Exception:  # noqa: BLE001
            continue
        img.thumbnail((640, 640), Image.LANCZOS)
        spots = [((0.08, 0.10), 0), ((0.08, 0.10), 0), ((0.5, 0.16), 0.5)]
        ax, ay = rng.choice([(0.08, 0.10), (0.08, 0.10), (0.5, 0.15), (0.5, 0.8)])
        boxes = paste_serial_glyphs(img, (ax, ay))
        if not boxes:
            continue
        # sometimes a second serial
        if rng.random() < 0.35:
            b2 = paste_serial_glyphs(img, rng.choice([(0.5, 0.82), (0.08, 0.10)]))
            if b2:
                boxes += b2
        angle = rng.choice([0, 0, 0, rng.uniform(-25, 25),
                             rng.uniform(-180, 180)])
        fill = tuple(rng.randint(120, 210) for _ in range(3))
        if angle:
            img, boxes, _ = rotate_with_boxes(img, angle, boxes, fill)
        img = augment(img)
        img.thumbnail((640, 640), Image.LANCZOS)
        # rescale boxes to final size
        fw, fh = img.size
        rw = img.size[0]
        W, H = img.size
        split = "train" if rng.random() < 0.9 else "val"
        base = f"dig_{i:06d}"
        img.save(os.path.join(OUT, "images", split, base + ".jpg"), quality=88)
        with open(os.path.join(OUT, "labels", split, base + ".txt"), "w") as f:
            for (x1, y1, x2, y2, cls) in boxes:
                bw, bh = x2 - x1, y2 - y1
                if bw < 2 or bh < 2:
                    continue
                f.write(f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                        f"{bw / W:.6f} {bh / H:.6f}\n")
        count += 1
    # hard negatives without serials
    for i in range(N // 4):
        bg = rng.choice(negs)
        try:
            img = Image.open(bg).convert("RGB")
        except Exception:  # noqa: BLE001
            continue
        img.thumbnail((640, 640), Image.LANCZOS)
        if rng.random() < 0.5:
            img = img.rotate(rng.uniform(-180, 180), expand=True,
                            fillcolor=tuple(rng.randint(120, 210) for _ in range(3)))
        img = augment(img)
        split = "train" if rng.random() < 0.9 else "val"
        base = f"neg_{i:06d}"
        img.save(os.path.join(OUT, "images", split, base + ".jpg"), quality=88)
        open(os.path.join(OUT, "labels", split, base + ".txt"), "w").close()
    print(f"generated {count} serial images + {N//4} negatives")
    with open(os.path.join(OUT, "dataset.yaml"), "w") as f:
        f.write(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, c in enumerate(CLASSES):
            f.write(f"  {i}: {c}\n")


if __name__ == "__main__":
    main()
