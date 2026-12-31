#!/usr/bin/env python3
"""Synthetic Devanagari serial data generator.

Nepali banknote serials look like: <prefix letters> <6 digits> in Devanagari
script (e.g. "ख.स २२३८०२"), printed twice on the front (usually upper-left
and lower-right), in dark red or black ink.

This generator produces:
  1. Glyph images (single characters) for the CNN classifier.
  2. Serial line images (prefix + 6 digits) for segmentation training.
  3. Full-size images with pasted serials + YOLO-format bboxes.

Backgrounds are sampled from real note crops (guilloche/security print)
to match real texture.
"""
import glob
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

FONT_PATH = "/tmp/NotoSansDevanagari.ttf"
DEV_DIGITS = "०१२३४५६७८९"
# letters commonly used in Nepali serial prefixes (consonants + vowels)
PREFIX_LETTERS = ("क ख ग घ ङ च छ ज झ ट ठ ड ढ ण त थ द ध न प फ ब भ म य र ल व श ष स ह "
                  "अ आ इ ई उ ऊ ए ऐ ओ औ").split()
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/synthetic"
BG_DIR = "/tmp/hfdata/images"  # real note images for backgrounds
CLASSES = list(DEV_DIGITS) + PREFIX_LETTERS


def load_fonts():
    fonts = []
    for size in (40, 48, 56, 64, 72, 80, 96):
        try:
            fonts.append(ImageFont.truetype(FONT_PATH, size))
        except Exception:  # noqa: BLE001
            pass
    return fonts


FONTS = load_fonts()


def random_background(w, h, bg_pool, rng):
    if bg_pool and rng.random() < 0.85:
        f = rng.choice(bg_pool)
        try:
            img = Image.open(f).convert("RGB")
        except Exception:  # noqa: BLE001
            img = Image.new("RGB", (w, h), (200, 200, 200))
            return img
        # random crop of the right aspect
        for _ in range(10):
            if img.width >= w and img.height >= h:
                x = rng.randint(0, img.width - w)
                y = rng.randint(0, img.height - h)
                return img.crop((x, y, x + w, y + h))
            img = img.resize((max(w, img.width), max(h, img.height)), Image.LANCZOS)
        return img.resize((w, h), Image.LANCZOS)
    # plain paper-ish background
    base = rng.randint(150, 230)
    return Image.new("RGB", (w, h), (base, base - rng.randint(0, 15), base - rng.randint(0, 25)))


def augment(img, rng, heavy=True):
    """Photorealistic augmentation of a PIL image."""
    # slight rotation
    if rng.random() < 0.8:
        ang = rng.uniform(-8, 8) if heavy else rng.uniform(-3, 3)
        img = img.rotate(ang, expand=True, resample=Image.BICUBIC,
                         fillcolor=tuple(rng.randint(140, 220) for _ in range(3)))
    # blur
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 2.2)))
    # brightness / contrast
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.2))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.3))
    if rng.random() < 0.3:
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.7, 1.1))
    # noise
    if rng.random() < 0.5:
        sigma = rng.choice([4, 8, 12])
        a = np.asarray(img, dtype=np.float32)
        noise = np.random.normal(0, sigma, a.shape)
        a = np.clip(a + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(a)
    # jpeg artifacts
    if rng.random() < 0.4:
        import io
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=rng.randint(55, 90))
        buf.seek(0)
        img = Image.open(buf).copy()
    return img


def render_text_line(text, rng, ink=None, font=None):
    """Render a text line on transparent RGBA; returns (RGBA, bbox)."""
    font = font or rng.choice(FONTS)
    ink = ink or (rng.randint(0, 90), rng.randint(0, 60), rng.randint(0, 60))
    # measure
    tmp = Image.new("RGBA", (10, 10))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0] + 8
    h = bbox[3] - bbox[1] + 8
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.text((4 - bbox[0], 4 - bbox[1]), text, font=font, fill=ink + (rng.randint(180, 255),))
    return img


def make_serial_text(rng):
    """Random serial string: 1-3 prefix letters + '.' + 6 Devanagari digits."""
    n_prefix = rng.choice([1, 1, 2, 2, 2, 3])
    letters = "".join(rng.choice(PREFIX_LETTERS) for _ in range(n_prefix))
    if rng.random() < 0.5:
        letters = ".".join(letters) if n_prefix > 1 else letters
    digits = "".join(rng.choice(DEV_DIGITS) for _ in range(6))
    return letters + " " + digits


def glyph_dataset(n, out_dir, bg_pool, rng):
    """Single-character images for classifier training."""
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    for cls_i, cls in enumerate(CLASSES):
        cls_dir = os.path.join(out_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        per = n // len(CLASSES)
        for k in range(per):
            img = random_background(96, 96, bg_pool, rng)
            line = render_text_line(cls, rng)
            # paste at random position
            x = rng.randint(0, max(0, 96 - line.width))
            y = rng.randint(0, max(0, 96 - line.height))
            img.paste(line, (x, y), line)
            img = augment(img, rng)
            img.convert("RGB").save(os.path.join(cls_dir, f"{cls_i:02d}_{k:05d}.jpg"),
                                    quality=90)
            count += 1
    return count


def line_dataset(n, out_dir, bg_pool, rng, json_out):
    """Serial-line crops (for segmentation + OCR eval)."""
    os.makedirs(out_dir, exist_ok=True)
    meta = []
    for k in range(n):
        text = make_serial_text(rng)
        w = rng.randint(360, 720)
        h = rng.randint(70, 130)
        img = random_background(w, h, bg_pool, rng)
        line = render_text_line(text, rng)
        # scale line to fit
        scale = min(w * 0.92 / line.width, h * 0.85 / line.height, 1.6)
        line = line.resize((max(1, int(line.width * scale)),
                            max(1, int(line.height * scale))), Image.LANCZOS)
        x = (w - line.width) // 2
        y = (h - line.height) // 2
        img.paste(line, (x, y), line)
        img = augment(img, rng)
        # recompute paste bbox after augmentation approximately (augment keeps center)
        fn = f"line_{k:06d}.jpg"
        img.convert("RGB").save(os.path.join(out_dir, fn), quality=88)
        meta.append({"file": fn, "text": text})
    with open(json_out, "w") as f:
        json.dump(meta, f, ensure_ascii=False)
    return n


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    pyrng = random.Random(42)
    bg_pool = sorted(glob.glob(os.path.join(BG_DIR, "*.jpg")))
    print(f"{len(bg_pool)} backgrounds, {len(CLASSES)} classes")
    os.makedirs(OUT, exist_ok=True)
    n_g = glyph_dataset(30000, os.path.join(OUT, "glyphs"), bg_pool, pyrng)
    print("glyphs:", n_g)
    n_l = line_dataset(6000, os.path.join(OUT, "lines"), bg_pool, pyrng,
                       os.path.join(OUT, "lines.json"))
    print("lines:", n_l)
