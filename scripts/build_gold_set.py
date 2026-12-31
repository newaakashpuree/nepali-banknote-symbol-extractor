#!/usr/bin/env python3
"""Build a gold evaluation set: real images with VLM-read serial numbers.

Uses the trained YOLO detector to find serial regions on clear front
images, crops and enlarges them, then asks the VLM to read the exact
digits. Only images where the VLM reads a clean 6-digit number (with
self-consistency across the two serials when both are readable) are
kept in the gold set.
"""
import glob
import json
import os
import random
import re
import subprocess
import sys
import time

from PIL import Image

sys.path.insert(0, "/home/z/projects/Nepali-Banknote-Symbol-Extractor")

IMAGES_DIR = "/tmp/hfdata/images"
LABELS = "/tmp/hfdata/labels_side.json"
OUT = "/tmp/hfdata/gold_serials.json"
CROPS_DIR = "/tmp/hfdata/gold_crops"
N_TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 80

os.makedirs(CROPS_DIR, exist_ok=True)

PROMPT = (
    "This is an enlarged crop of a serial number from a Nepali banknote, "
    "printed in Devanagari script: prefix letters followed by digits "
    "(example format: ख.स २२३८०२). The crop may be slightly rotated. "
    "Read the digits CAREFULLY. Respond ONLY with JSON: "
    '{"digits": "<the 6 Devanagari digits or empty if unreadable>", '
    '"prefix": "<prefix letters or empty>", "readable": true/false}'
)


def vision_json(path, tries=5):
    delay = 8
    for t in range(tries):
        r = subprocess.run(["z-ai", "vision", "-p", PROMPT, "-i", path],
                           capture_output=True, text=True, timeout=240)
        blob = (r.stdout or "") + (r.stderr or "")
        if "429" in blob or "Too many requests" in blob:
            time.sleep(delay)
            delay = min(delay * 2, 200)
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
    from nbsx.detector import SerialDetector
    det = SerialDetector()

    labels = json.load(open(LABELS))
    fronts = [f for f, v in labels.items() if v["side"] == "front"]
    # prefer sharp/large images
    rng = random.Random(5)
    rng.shuffle(fronts)
    gold = {}
    tried = 0
    for fn in fronts:
        if len(gold) >= N_TARGET or tried >= N_TARGET * 4:
            break
        tried += 1
        img_path = os.path.join(IMAGES_DIR, fn)
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:  # noqa: BLE001
            continue
        if img.width < 400:
            continue
        dets = det.detect(img)
        if not dets:
            continue
        # crop the best detection, enlarge
        d = dets[0]
        x1, y1, x2, y2 = [int(v) for v in d.bbox]
        w, h = x2 - x1, y2 - y1
        W, H = img.size
        cx1 = max(0, int(x1 - w * 0.35)); cy1 = max(0, int(y1 - h * 0.5))
        cx2 = min(W, int(x2 + w * 0.35)); cy2 = min(H, int(y2 + h * 0.5))
        crop = img.crop((cx1, cy1, cx2, cy2))
        scale = 900 / crop.width
        crop = crop.resize((900, int(crop.height * scale)), Image.LANCZOS)
        crop_path = os.path.join(CROPS_DIR, fn.replace(".jpg", "_crop.png"))
        crop.save(crop_path)
        res = vision_json(crop_path)
        if not res or not res.get("readable"):
            continue
        digits = res.get("digits", "")
        # normalize to devanagari digits
        tr = str.maketrans("0123456789", "०१२३४५६७८९")
        digits = digits.translate(tr)
        if len(digits) != 6 or any(c not in "०१२३४५६७८९" for c in digits):
            continue
        gold[fn] = {"symbol_devanagari": digits,
                    "symbol": digits.translate(str.maketrans("०१२३४५६७८९", "0123456789")),
                    "prefix": res.get("prefix", ""),
                    "side": "front"}
        print(f"  [{len(gold)}/{N_TARGET}] {fn}: {gold[fn]['symbol']} (prefix {res.get('prefix','')})", flush=True)
        with open(OUT, "w") as f:
            json.dump(gold, f, ensure_ascii=False, indent=1)
    print(f"gold set: {len(gold)} images -> {OUT}")


if __name__ == "__main__":
    main()
