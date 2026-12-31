"""Basic usage examples for NBSX — Nepali Banknote Symbol Extractor.

Run from the repo root:
    python examples/basic_usage.py <image.jpg>
"""
import sys

from nbsx import Pipeline


def main(path):
    pipe = Pipeline()

    # --- simplest usage ---
    result = pipe.process(path)

    if result.success:
        print(f"Symbol (English):   {result.symbol_english}")
        print(f"Symbol (Devanagari): {result.symbol_devanagari}")
        print(f"Confidence:          {result.confidence:.0%}")
    elif result.action == "turn_around":
        print("Please turn the note around:")
        print(f"  {result.message}")
    else:
        print(f"Rejected: {result.message}")

    # --- full result fields ---
    print("\nFull result:")
    print(f"  success        = {result.success}")
    print(f"  action         = {result.action}")
    print(f"  is_nepali      = {result.is_nepali}")
    print(f"  side           = {result.side}")
    print(f"  symbol         = {result.symbol_english or '-'}")
    print(f"  elapsed_ms     = {result.elapsed_ms}")

    # --- JSON output for integration into other apps ---
    import json
    from dataclasses import asdict
    print("\nJSON:")
    print(json.dumps(asdict(result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
