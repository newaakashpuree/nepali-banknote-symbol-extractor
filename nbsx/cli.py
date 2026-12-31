"""NBSX command line interface.

Usage:
  python -m nbsx image1.jpg [image2.jpg ...]     # extract symbols
  python -m nbsx --json image.jpg               # machine-readable output
  python -m nbsx --annotated out.jpg image.jpg   # save visualization
  python -m nbsx --verbose image.jpg            # debug logs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def build_parser():
    p = argparse.ArgumentParser(
        prog="nbsx",
        description="Nepali Banknote Symbol eXtractor — verify a Nepali "
                    "banknote, check the side, and read the 6-digit Devanagari "
                    "serial number (returned in English numerals). Runs offline.")
    p.add_argument("images", nargs="+", help="image file(s) to process")
    p.add_argument("--json", action="store_true", help="print JSON output")
    p.add_argument("--annotated", metavar="DIR_OR_FILE",
                   help="save annotated debug image(s)")
    p.add_argument("--verbose", action="store_true", help="verbose logs")
    return p


def annotate(result, img, out_path):
    """Draw detections and the read symbol on the image."""
    from PIL import ImageDraw
    img = img.copy()
    d = ImageDraw.Draw(img)
    for det in result.get("detections", []):
        x1, y1, x2, y2 = det["bbox"]
        d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=4)
    symbol = result.get("symbol_english", "")
    if symbol:
        d.text((12, 12), f"SYMBOL: {symbol}", fill=(255, 0, 0))
    img.save(out_path, quality=92)
    return out_path


def main(argv=None):
    args = build_parser().parse_args(argv)
    from .pipeline import Pipeline
    pipe = Pipeline(verbose=args.verbose)

    out_dir = None
    single_file = None
    if args.annotated:
        out = Path(args.annotated)
        if out.suffix and len(args.images) == 1:
            single_file = out
            out.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_dir = out
            out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for path in args.images:
        res = pipe.process_json(path)
        results.append(res)
        if args.json:
            continue
        # human-friendly
        ok = "OK " if res["success"] else "-- "
        sym = res.get("symbol_english") or ""
        line = f"{ok}{path}"
        if sym:
            line += f"  symbol={sym}  (devanagari {res.get('symbol_devanagari','')})"
        elif res["action"] == "turn_around":
            line += "  [TURN AROUND] " + res["message"]
        else:
            line += "  [REJECTED] " + res["message"]
        print(line, file=sys.stderr)
        if single_file or out_dir:
            from .utils import load_image
            img = load_image(path)
            img.thumbnail((1400, 1400))
            if single_file:
                annotate(res, img, str(single_file))
            else:
                dest = out_dir / (Path(path).stem + "_annotated.jpg")
                annotate(res, img, str(dest))
    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    return 0 if all(r["success"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
