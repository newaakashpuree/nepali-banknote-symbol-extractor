#!/usr/bin/env python3
"""Download the 34data/nepali-currency-dataset from HuggingFace datasets-server.

The dataset is a single 1.78GB parquet; the CDN 'resolve' endpoint is rate
limited from this network, so we use the datasets-server /rows API which
returns rows (base64 images) in pages of 100.
"""
import base64
import io
import json
import os
import sys
import time
import urllib.request
import urllib.error

API = ("https://datasets-server.huggingface.co/rows"
       "?dataset=34data%2Fnepali-currency-dataset&config=default&split=train"
       "&offset={offset}&length=100")
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/images"
STATE_FILE = os.path.join(os.path.dirname(OUT_DIR.rstrip("/")), "dl_state.json")
os.makedirs(OUT_DIR, exist_ok=True)

TOTAL = 8000
PAGE = 100


def http_get_json(url, tries=8):
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            wait = min(60, 5 * attempt)
            print(f"  attempt {attempt}/{tries} failed ({e}); sleeping {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"failed after {tries} tries: {url}")


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {"done_until": 0, "files": 0}


def save_state(s):
    with open(STATE_FILE, "w") as f:
        json.dump(s, f)


def main():
    state = load_state()
    start = state["done_until"]
    print(f"resuming at offset {start}", flush=True)
    t0 = time.time()
    for offset in range(start, TOTAL, PAGE):
        data = http_get_json(API.format(offset=offset))
        rows = data.get("rows", [])
        if not rows:
            print(f"offset {offset}: no rows returned, stopping", flush=True)
            break
        for r in rows:
            row = r["row"]
            fn = os.path.basename(row["filename"])
            b = base64.b64decode(row["image"])
            with open(os.path.join(OUT_DIR, fn), "wb") as f:
                f.write(b)
        state["done_until"] = offset + PAGE
        state["files"] += len(rows)
        save_state(state)
        el = time.time() - t0
        print(f"[{offset + len(rows):4d}/{TOTAL}] saved {len(rows)} images "
              f"({el:.0f}s elapsed)", flush=True)
    print(f"DONE: {state['files']} images in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
