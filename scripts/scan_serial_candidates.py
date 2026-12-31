#!/usr/bin/env python3
"""Scan dataset images for readable serials (VLM-assisted, 2 calls/image).

1st call on a downscaled full image: is a serial visible, rough bbox.
2nd call on the padded+zoomed crop: read the exact 6 digits.

Output: /tmp/hfdata/gold_serials.json  {fn: {symbol, symbol_devanagari, bbox}}
Also saves crops for training data.
"""
import json
import os
import random
import re
import subprocess
import sys
import time

from PIL import Image

IMAGES_DIR = "/tmp/hfdata/images"
LABELS = "/tmp/hfdata/labels_side.json"
OUT = "/tmp/hfdata/gold_serials.json"
CROPS_DIR = "/tmp/hfdata/gold_crops"
N_SCAN = int(sys.argv[1]) if len(sys.argv) > 1 else 120
os.makedirs(CROPS_DIR, exist_ok=True)

P1 = (
    "Photo of a Nepali banknote. A serial number (Devanagari prefix letters + a "
    "row of 6 digits, printed in red or black ink) may or may not be visible. "
    "Respond ONLY with JSON: {\"serial_visible\": true/false, \"bbox_0_1000\": "
    "[x1,y1,x2,y2], \"sharp\": \"yes|no\"}. bbox = tight box around ONE serial "
    "in THIS image, normalized 0-1000. If no serial is visible, serial_visible=false."
)
P2 = (
    "Enlarged crop of a serial number from a Nepali banknote (Devanagari prefix "
    "letters + 6 digits, may be slightly rotated/blurry). Read it CAREFULLY. "
    "Respond ONLY with JSON: {\"digits\": \"<6 Devanagari digits>\", \"prefix\": "
    "\"<letters>\", \"readable\": true/false}. Use empty strings if unreadable."
)


def vision(path, prompt, tries=5):
    delay = 8
    for t in range(tries):
        r = subprocess.run(["z-ai", "vision", "-p", prompt, "-i", path],
                           capture_output=True, text=True, timeout=240)
        blob = (r.stdout or "") + (r.stderr or "")
        if "429" in blob or "Too many requests" in blob:
            time.sleep(delay)
            delay = min(delay * 2, 180)
            continue
        if r.returncode != 0:
            time.sleep(4)
            continue
        start = r.stdout.find("{")
        if start < 0:
            time.sleep(3)
            continue
        for end in range(len(r.stdout), start, -1):
            if r.stdout[end - 1] != "}":
                continue
            try:
                obj = json.loads(r.stdout[start:end])
            except json.JSONDecodeError:
                continue
            if "choices" in obj:
                content = obj["choices"][0]["message"]["content"]
                m = re.search(r"\{.*\}", content, re.S)
                if m:
                    try:
                        return json.loads(m.group(0))
                    except json.JSONDecodeError:
                        pass
        time.sleep(3)
    return None


def main():
    labels = json.load(open(LABELS))
    fronts = [f for f, v in labels.items() if v["side"] == "front"]
    # prefer larger images (bigger serials), but keep mix
    by_size = []
    for f in fronts:
        try:
            w, h = Image.open(os.path.join(IMAGES_DIR, f)).size
            by_size.append((w * h, f))
        except Exception:  # noqa: BLE001
            pass
    by_size.sort(reverse=True)
    ordered = [f for _, f in by_size]
    rng = random.Random(9)
    top = ordered[: N_SCAN // 2]
    rest = ordered[N_SCAN // 2:]
    rng.shuffle(rest)
    candidates = top + rest[: N_SCAN // 2]

    gold = {}
    if os.path.exists(OUT):
        gold = json.load(open(OUT))
    scanned = 0
    for fn in candidates:
        if fn in gold:
            continue
        scanned += 1
        if scanned > N_SCAN:
            break
        img_path = os.path.join(IMAGES_DIR, fn)
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        small = img.copy()
        small.thumbnail((1000, 1000))
        small.save("/tmp/scan_full.png", quality=90)
        r1 = vision("/tmp/scan_full.png", P1)
        if not r1 or not r1.get("serial_visible"):
            continue
        bb = r1.get("bbox_0_1000")
        if not bb or len(bb) != 4:
            continue
        x1 = max(0, bb[0] / 1000 * W); y1 = max(0, bb[1] / 1000 * H)
        x2 = min(W, bb[2] / 1000 * W); y2 = min(H, bb[3] / 1000 * H)
        w, h = x2 - x1, y2 - y1
        if w < 8 or h < 4 or w * h == 0:
            continue
        # generous pad + zoom
        px, py = w * 0.8, h * 1.2
        cx1 = max(0, x1 - px); cy1 = max(0, y1 - py)
        cx2 = min(W, x2 + px); cy2 = min(H, y2 + py)
        crop = img.crop((cx1, cy1, cx2, cy2))
        scale = 1000 / crop.width
        if scale > 1:
            crop = crop.resize((1000, int(crop.height * scale)), Image.LANCZOS)
        else:
            crop = crop.resize((1000, int(crop.height * 1000 / crop.width)), Image.LANCZOS)
        crop_path = os.path.join(CROPS_DIR, fn.replace(".jpg", ".png"))
        crop.save(crop_path)
        r2 = vision(crop_path, P2)
        if not r2 or not r2.get("readable"):
            continue
        digits = (r2.get("digits") or "").strip()
        tr = str.maketrans("0123456789", "०१२३४५६७८९")
        digits = digits.translate(tr)
        if len(digits) != 6 or any(c not in "०१२३४५६७८९" for c in digits):
            continue
        gold[fn] = {
            "symbol": digits.translate(str.maketrans("०१२३४५६७८९", "0123456789")),
            "symbol_devanagari": digits,
            "prefix": r2.get("prefix", ""),
            "bbox_full": [cx1, cy1, cx2, cy2],
            "sharp": r1.get("sharp", ""),
        }
        print(f"[{len(gold)}] {fn}: {gold[fn]['symbol']} prefix={gold[fn]['prefix']}",
              flush=True)
        with open(OUT, "w") as f:
            json.dump(gold, f, ensure_ascii=False, indent=1)
    print(f"done: {len(gold)} gold images")


if __name__ == "__main__":
    main()
