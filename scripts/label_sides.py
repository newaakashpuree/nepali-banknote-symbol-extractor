#!/usr/bin/env python3
"""Label images (side: front/back, denomination) via VLM on 2x2 grids.

v2: robust parsing — checks stdout+stderr for 429, logs raw failures,
handles cells given as list/dict, int or string keys.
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

IMAGES_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/images"
SAMPLE_FILE = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hfdata/label_sample.json"
OUT_FILE = sys.argv[3] if len(sys.argv) > 3 else "/tmp/hfdata/labels_side.json"
N = int(sys.argv[4]) if len(sys.argv) > 4 else 400

rng = random.Random(7)
RAW_LOG = OUT_FILE + ".raw.log"

PROMPT = (
    "This is a 2x2 grid of four photos of banknotes, cells numbered 1-4 "
    "(row-major: top-left=1, top-right=2, bottom-left=3, bottom-right=4). "
    "For EACH cell respond with one line in STRICT JSON: "
    '{"cells": [{"n": 1, "side": "front|back|unclear", "denom": "5|10|20|50|100|500|1000|other|unclear", '
    '"currency": "nepali|foreign|unclear"}]}. '
    "front = the side with serial numbers and governor signature / bank name text; "
    "back = the other side (artwork, no serial). For Nepali notes the FRONT has "
    "'नेपाल राष्ट्र बैंक' text and Devanagari serial numbers. Respond with JSON only."
)


def make_grid(paths, out_png):
    tiles = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((520, 520))
        tiles.append(im)
    cw = max(t.width for t in tiles)
    ch = max(t.height for t in tiles)
    canvas = Image.new("RGB", (cw * 2 + 12, ch * 2 + 12), (255, 255, 255))
    pos = [(4, 4), (cw + 8, 4), (4, ch + 8), (cw + 8, ch + 8)]
    for t, (x, y) in zip(tiles, pos):
        canvas.paste(t, (x, y))
    canvas.save(out_png, quality=87)


def extract_cells(res):
    """Normalize cells from a parsed VLM response."""
    cells_raw = res.get("cells") if isinstance(res, dict) else res
    out = {}
    if isinstance(cells_raw, dict):
        for k, v in cells_raw.items():
            try:
                out[int(k)] = v if isinstance(v, dict) else {}
            except (TypeError, ValueError):
                pass
    elif isinstance(cells_raw, list):
        for c in cells_raw:
            if not isinstance(c, dict):
                continue
            n = c.get("n", c.get("cell", c.get("number")))
            try:
                out[int(n)] = c
            except (TypeError, ValueError):
                pass
    return out


def parse_cli_response(stdout):
    """The CLI prints a JSON object with choices[0].message.content inside."""
    # find the outermost JSON object
    start = stdout.find("{")
    if start < 0:
        return None
    # try progressive parses
    for end in range(len(stdout), start, -1):
        if stdout[end - 1] != "}":
            continue
        try:
            obj = json.loads(stdout[start:end])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "choices" in obj:
            try:
                content = obj["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                return None
            return content
    return None


def vision_json(path, tries=6):
    delay = 8
    for t in range(tries):
        r = subprocess.run(["z-ai", "vision", "-p", PROMPT, "-i", path],
                           capture_output=True, text=True, timeout=240)
        blob = (r.stdout or "") + (r.stderr or "")
        if "429" in blob or "Too many requests" in blob:
            print(f"    429; backoff {delay}s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 240)
            continue
        if r.returncode != 0:
            with open(RAW_LOG, "a") as f:
                f.write(f"--- {path} rc={r.returncode}\n{(r.stderr or '')[:500]}\n")
            time.sleep(5)
            continue
        content = parse_cli_response(r.stdout)
        if content:
            # content may itself be JSON (possibly fenced)
            c = content.strip()
            c = re.sub(r"^```(json)?", "", c).strip()
            c = re.sub(r"```$", "", c).strip()
            m = re.search(r"\{.*\}", c, re.S)
            if m:
                try:
                    return m.group(0), json.loads(m.group(0))
                except json.JSONDecodeError:
                    pass
        with open(RAW_LOG, "a") as f:
            f.write(f"--- {path} noparse\n{(r.stdout or '')[:400]}\n")
        time.sleep(3)
    return None, None


def main():
    with open(SAMPLE_FILE) as f:
        sample = json.load(f)[:N]
    labels = {}
    if os.path.exists(OUT_FILE):
        with open(OUT_FILE) as f:
            labels = json.load(f)
    todo = [s for s in sample if s not in labels]
    print(f"{len(todo)} of {len(sample)} left to label", flush=True)
    for i in range(0, len(todo), 4):
        batch = todo[i:i + 4]
        png = "/tmp/label_grid.png"
        try:
            make_grid([os.path.join(IMAGES_DIR, b) for b in batch], png)
        except Exception as e:  # noqa: BLE001
            print("grid failed", e, flush=True)
            continue
        raw, res = vision_json(png)
        if res is None:
            print(f"  [{i//4}] FAILED", flush=True)
            time.sleep(15)
            continue
        cells = extract_cells(res)
        if not cells:
            with open(RAW_LOG, "a") as f:
                f.write(f"--- {png} nocells\n{str(raw)[:600]}\n")
        for k, fn in enumerate(batch, start=1):
            c = cells.get(k, {})
            labels[fn] = {
                "side": str(c.get("side", "unclear")).lower(),
                "denom": str(c.get("denom", "unclear")).lower(),
                "currency": str(c.get("currency", "unclear")).lower(),
            }
        with open(OUT_FILE, "w") as f:
            json.dump(labels, f, ensure_ascii=False, indent=1)
        print(f"  [{len(labels)}/{len(sample)}] "
              f"{[(labels[b]['side'], labels[b]['denom']) for b in batch]}", flush=True)
        time.sleep(rng.uniform(1.5, 3.5))
    print("DONE", len(labels), flush=True)


if __name__ == "__main__":
    main()
