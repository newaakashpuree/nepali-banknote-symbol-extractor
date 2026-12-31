#!/usr/bin/env python3
"""Score the FULL NBSX pipeline on the synthetic-on-real eval set.

Kinds:
  nepali_front_serial -> expect success + exact 6-digit symbol match
  nepali_back         -> expect turn_around
  negative            -> expect reject
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, "/home/z/projects/Nepali-Banknote-Symbol-Extractor")

EVAL_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/eval"
MAX_N = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9


def main():
    from nbsx import Pipeline
    pipe = Pipeline(verbose=False)
    meta = json.load(open(os.path.join(EVAL_DIR, "eval.json")))[:MAX_N]
    stats = Counter()
    details = {"symbol": [], "side": [], "reject": []}
    for i, m in enumerate(meta):
        path = os.path.join(EVAL_DIR, "images", m["file"])
        r = pipe.process(path)
        kind = m["kind"]
        if kind == "nepali_front_serial":
            stats["front_total"] += 1
            if r.action == "turn_around":
                stats["front_wrong_side"] += 1
                details["side"].append((m["file"], r.action))
            elif r.action == "reject":
                stats["front_rejected"] += 1
            elif r.success and r.symbol_english == m["symbol"]:
                stats["symbol_exact"] += 1
            elif r.success:
                stats["symbol_wrong"] += 1
                details["symbol"].append(
                    (m["file"], m["symbol"], r.symbol_english, r.confidence))
            else:
                stats["front_unreadable"] += 1
        elif kind == "nepali_back":
            stats["back_total"] += 1
            if r.action == "turn_around":
                stats["back_correct"] += 1
            else:
                stats["back_wrong"] += 1
                details["side"].append((m["file"], r.action))
        else:
            stats["neg_total"] += 1
            if r.action == "reject" and not r.is_nepali:
                stats["neg_correct"] += 1
            else:
                stats["neg_wrong"] += 1
                details["reject"].append((m["file"], r.action))
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(meta)} ...", flush=True)
    print("\n===== RESULTS =====")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    if stats["front_total"]:
        ex = stats["symbol_exact"]
        tot = stats["front_total"]
        print(f"\n  symbol accuracy: {ex}/{tot} = {ex/tot:.1%}")
    if stats["back_total"]:
        print(f"  turn-around accuracy: {stats['back_correct']}/{stats['back_total']}")
    if stats["neg_total"]:
        print(f"  rejection accuracy: {stats['neg_correct']}/{stats['neg_total']}")
    print("\nwrong symbol samples (file, expected, got):")
    for d in details["symbol"][:10]:
        print("  ", d)
    print("wrong side samples:", details["side"][:10])
    print("wrong reject samples:", details["reject"][:10])


if __name__ == "__main__":
    main()
