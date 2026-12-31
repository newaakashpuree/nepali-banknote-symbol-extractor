#!/usr/bin/env python3
"""Filter collected negative images with the VLM.

Keeps only: real foreign banknotes or clean non-banknote photos.
Rejects: Nepali notes, watermarked stock previews, broken images,
screenshots with text overlays, coins-only images.
"""
import glob
import json
import os
import re
import subprocess
import sys

NEG_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/negatives"
KEEP_DIR = os.path.join(os.path.dirname(NEG_DIR.rstrip("/")), "negatives_clean")
os.makedirs(KEEP_DIR, exist_ok=True)

PROMPT = (
    "Classify this image for a banknote-detection training set. Respond in STRICT JSON only: "
    '{"keep": true/false, "category": "foreign_banknote|non_banknote_photo|nepali_banknote|'
    'watermarked|broken", "desc": "<5-10 word description>"} '
    "keep=false if the image is a Nepali banknote, contains watermarks/stock-preview text overlays, "
    "is a screenshot of a webpage, is only coins (no paper note), or is broken/too small. "
    "keep=true only for clean foreign banknotes or clean photos that are clearly not any banknote."
)


def vision(path, tries=3):
    for t in range(tries):
        r = subprocess.run(
            ["z-ai", "vision", "-p", PROMPT, "-i", path],
            capture_output=True, text=True, timeout=180)
        m = re.search(r"\{.*\}", r.stdout, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
    return None


files = sorted(glob.glob(os.path.join(NEG_DIR, "*")))
print(len(files), "files")
stats = {}
import shutil
for i, f in enumerate(files):
    try:
        from PIL import Image
        img = Image.open(f)
        img.verify()
    except Exception:  # noqa: BLE001
        stats["broken"] = stats.get("broken", 0) + 1
        continue
    r = vision(f)
    if r is None:
        stats["unparsed"] = stats.get("unparsed", 0) + 1
        continue
    cat = r.get("category", "?")
    if r.get("keep"):
        shutil.copy(f, os.path.join(KEEP_DIR, os.path.basename(f)))
        stats["kept_" + cat] = stats.get("kept_" + cat, 0) + 1
    else:
        stats["drop_" + cat] = stats.get("drop_" + cat, 0) + 1
    if (i + 1) % 25 == 0:
        print(f"{i+1}/{len(files)} stats={stats}", flush=True)
print("FINAL", stats)
print("kept files:", len(glob.glob(os.path.join(KEEP_DIR, "*"))))
