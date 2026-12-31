#!/usr/bin/env python3
"""Relabel front/back INDIVIDUALLY (more reliable than 2x2 grids).

For every unique labeled image: one VLM call with the individual-image
protocol (front = serial numbers / governor signature visible).
Checkpointed; resumable.
"""
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time

from PIL import Image

IMAGES_DIR = "/tmp/hfdata/images"
LABELS_IN = "/tmp/hfdata/labels_side.json"
LABELS_OUT = "/tmp/hfdata/labels_side_v2.json"

PROMPT = (
    "Is this the FRONT or BACK of a Nepali banknote? The note may be "
    "rotated or flipped — check content, not orientation. FRONT = has "
    "serial numbers (Devanagari letters + 6 digits) and/or governor "
    "signature; BACK = artwork/animal scene without serial numbers. "
    "Respond ONLY with JSON: "
    '{"side": "front|back|unclear", "serial_visible": true/false, '
    '"why": "<one line>"}'
)


def vision(path, tries=5):
    delay = 8
    for t in range(tries):
        r = subprocess.run(["z-ai", "vision", "-p", PROMPT, "-i", path],
                           capture_output=True, text=True, timeout=240)
        blob = (r.stdout or "") + (r.stderr or "")
        if "429" in blob or "Too many requests" in blob:
            time.sleep(delay)
            delay = min(delay * 2, 150)
            continue
        if r.returncode != 0:
            time.sleep(4)
            continue
        start = r.stdout.find("{")
        if start < 0:
            time.sleep(2)
            continue
        for end in range(len(r.stdout), start, -1):
            if r.stdout[end - 1] != "}":
                continue
            try:
                obj = json.loads(r.stdout[start:end])
            except json.JSONDecodeError:
                continue
            if "choices" in obj:
                c = obj["choices"][0]["message"]["content"]
                m = re.search(r"\{.*\}", c, re.S)
                if m:
                    try:
                        return json.loads(m.group(0))
                    except json.JSONDecodeError:
                        pass
        time.sleep(2)
    return None


def main():
    labels = json.load(open(LABELS_IN))
    fns = [f for f, v in labels.items() if v["side"] in ("front", "back")]
    # dedup byte-identical
    seen, uniq = set(), []
    for f in fns:
        h = hashlib.md5(open(os.path.join(IMAGES_DIR, f), "rb").read()).hexdigest()
        if h not in seen:
            seen.add(h)
            uniq.append(f)
    print(f"{len(uniq)} unique images to relabel")
    out = {}
    if os.path.exists(LABELS_OUT):
        out = json.load(open(LABELS_OUT))
    todo = [f for f in uniq if f not in out]
    print(f"{len(todo)} left")
    for k, f in enumerate(todo):
        img = Image.open(os.path.join(IMAGES_DIR, f)).convert("RGB")
        img.thumbnail((760, 760))
        img.save("/tmp/relabel.png", quality=88)
        r = vision("/tmp/relabel.png")
        if r is None:
            continue
        out[f] = {"side": r.get("side", "unclear"),
                   "serial_visible": r.get("serial_visible", None),
                   "denom": labels.get(f, {}).get("denom", ""),
                   "why": r.get("why", "")[:120]}
        with open(LABELS_OUT, "w") as fo:
            json.dump(out, fo, ensure_ascii=False, indent=1)
        if (k + 1) % 20 == 0:
            print(f"{k+1}/{len(todo)} done", flush=True)
    print("DONE", len(out))


if __name__ == "__main__":
    main()
