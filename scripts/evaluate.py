#!/usr/bin/env python3
"""Evaluate the NBSX pipeline on a gold set + negatives + backs.

Gold set format (JSON): {"filename": {"symbol": "223802", "side": "front"}, ...}
Reports: symbol accuracy, side accuracy, rejection accuracy.
"""
import glob
import json
import os
import sys

sys.path.insert(0, "/home/z/projects/Nepali-Banknote-Symbol-Extractor")

IMAGES_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/images"
GOLD = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hfdata/gold_serials.json"
NEG_DIR = sys.argv[3] if len(sys.argv) > 3 else "/tmp/hfdata/negatives2_clean"
LABELS = "/tmp/hfdata/labels_side.json"


def main():
    from nbsx import Pipeline
    pipe = Pipeline(verbose=False)

    gold = json.load(open(GOLD))
    print(f"=== GOLD SYMBOL SET: {len(gold)} images ===")
    sym_correct = side_correct = 0
    rows = []
    for fn, meta in gold.items():
        path = os.path.join(IMAGES_DIR, fn)
        if not os.path.exists(path):
            print(f"  missing {fn}")
            continue
        r = pipe.process(path)
        exp_sym = meta.get("symbol", "")
        ok = r.success and r.symbol_english == exp_sym
        sym_correct += int(ok)
        rows.append((fn, exp_sym, r.symbol_english if r.success else "-",
                     r.action, r.side, round(r.confidence, 2), r.elapsed_ms))
        mark = "OK " if ok else "!! "
        print(f"  {mark}{fn}: expected={exp_sym} got={r.symbol_english or '-'} "
              f"action={r.action} side={r.side} conf={r.confidence:.2f} {r.elapsed_ms:.0f}ms")
    if rows:
        print(f"symbol accuracy: {sym_correct}/{len(rows)} = {sym_correct/len(rows):.1%}")

    # side consistency using VLM labels
    print("\n=== SIDE CHECK (VLM-labeled sample) ===")
    if os.path.exists(LABELS):
        labels = json.load(open(LABELS))
        n = ok = 0
        backs = [f for f, v in labels.items() if v["side"] == "back"]
        fronts = [f for f, v in labels.items() if v["side"] == "front"]
        for f in backs[:60] + fronts[:60]:
            r = pipe.process(os.path.join(IMAGES_DIR, f))
            n += 1
            ok += int(r.side == labels[f]["side"] or (labels[f]["side"] == "back" and r.action == "turn_around"))
        print(f"side accuracy: {ok}/{n} = {ok/n:.1%}")

    # negatives: everything must be rejected
    print("\n=== NEGATIVES (foreign + non-banknote) ===")
    negs = sorted(glob.glob(os.path.join(NEG_DIR, "*.jpg")))
    n = ok = 0
    for f in negs:
        r = pipe.process(f)
        n += 1
        ok += int(not r.is_nepali and r.action == "reject")
    print(f"rejection accuracy: {ok}/{n} = {ok/n:.1%}")


if __name__ == "__main__":
    main()
