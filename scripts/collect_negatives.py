#!/usr/bin/env python3
"""Collect negative-class images via z-ai image-search (v2).

- Query slug goes into the filename so per-query calibration is possible.
- Currency-specific queries are trusted to be foreign banknotes
  (used to calibrate the Nepali-similarity ceiling).
- Generic queries add non-banknote photos and mixed notes.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

OUT = "/tmp/hfdata/negatives2"
os.makedirs(OUT, exist_ok=True)

QUERIES = [
    # currency-specific (banknote domain)
    "US dollar banknote front side photograph",
    "US one hundred dollar bill close up",
    "euro banknote front side photograph",
    "euro 50 note front and back",
    "Indian rupee banknote photograph",
    "Indian 500 rupee note front",
    "Chinese yuan renminbi banknote photograph",
    "Pakistani rupee banknote photograph",
    "Bangladeshi taka banknote photograph",
    "Japanese yen banknote photograph",
    "British pound sterling banknote photograph",
    "Australian dollar banknote photograph",
    "Canadian dollar banknote photograph",
    "Swiss franc banknote photograph",
    "Russian ruble banknote photograph",
    "Thai baht banknote photograph",
    "Sri Lankan rupee banknote photograph",
    "Bhutanese ngultrum banknote photograph",
    "Indonesian rupiah banknote photograph",
    "Mexican peso banknote photograph",
    "Brazilian real banknote photograph",
    "South Korean won banknote photograph",
    "Vietnamese dong banknote photograph",
    "Malaysian ringgit banknote photograph",
    # non-banknote domain
    "plain paper texture close up",
    "book page with printed text",
    "hand holding white paper",
    "wooden table surface photo",
    "credit card on table",
    "coins pile on table",
    "passport document photo",
    "receipt paper on table",
    "newspaper page close up",
    "cardboard box surface",
    "colored paper sheets stack",
]


def slug(q):
    return re.sub(r"[^a-z0-9]+", "-", q.lower()).strip("-")[:40]


def search(query, gl="us", count=15):
    for attempt in range(4):
        try:
            r = subprocess.run(
                ["z-ai", "image-search", "-q", query, "-c", str(count),
                 "--gl", gl, "--no-rank"],
                capture_output=True, text=True, timeout=180)
            m = re.search(r"\{.*\}", r.stdout, re.S)
            if not m:
                raise ValueError("no JSON")
            d = json.loads(m.group(0))
            if d.get("success"):
                return d["results"]
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt+1}: {e}", flush=True)
            time.sleep(15)
    return []


def download(url, dest):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            b = r.read()
        if len(b) < 8000:
            return False
        with open(dest, "wb") as f:
            f.write(b)
        return True
    except Exception:  # noqa: BLE001
        return False


total = 0
for q in QUERIES:
    s = slug(q)
    results = search(q)
    n = 0
    for i, res in enumerate(results):
        url = res["original_url"]
        if download(url, os.path.join(OUT, f"{s}--{i:02d}.jpg")):
            n += 1
    total += n
    print(f"{s}: {n}/{len(results)} downloaded (total {total})", flush=True)
    time.sleep(3)
print("DONE total:", total)
