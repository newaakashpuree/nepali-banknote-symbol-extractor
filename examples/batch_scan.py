"""Batch scanning example: process a folder of scanned banknotes.

Run from the repo root:
    python examples/batch_scan.py <folder> [--out results.json]

Every image in the folder is processed and a summary table is printed;
optionally results are saved as JSON for downstream use.
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nbsx import Pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out")
    args = ap.parse_args()

    images = sorted(
        glob.glob(os.path.join(args.folder, "*.jpg")) +
        glob.glob(os.path.join(args.folder, "*.jpeg")) +
        glob.glob(os.path.join(args.folder, "*.png")))
    if not images:
        print("no images found")
        return 1

    pipe = Pipeline(verbose=False)
    results = []
    t0 = time.time()
    for path in images:
        r = pipe.process(path)
        d = {
            "file": os.path.basename(path),
            "action": r.action,
            "symbol": r.symbol_english if r.success else None,
            "side": r.side,
            "message": r.message,
            "confidence": round(r.confidence, 3),
            "ms": r.elapsed_ms,
        }
        results.append(d)
        mark = {"extract_symbol": "OK ", "turn_around": "FLIP",
                "reject": "REJ ", "error": "ERR "}[r.action]
        sym = r.symbol_english or "-"
        print(f"[{mark}] {d['file']:32s} symbol={sym:8s} side={r.side or '-':6s} "
              f"conf={d['confidence']:.2f} {d['ms']:.0f}ms")
    dt = time.time() - t0
    n_ok = sum(1 for r in results if r["action"] == "extract_symbol")
    n_flip = sum(1 for r in results if r["action"] == "turn_around")
    n_rej = sum(1 for r in results if r["action"] == "reject")
    print(f"\n{len(results)} images in {dt:.1f}s "
          f"({dt/len(results):.1f}s/image): {n_ok} symbols, "
          f"{n_flip} turn-around, {n_rej} rejected")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
