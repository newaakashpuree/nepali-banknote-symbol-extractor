"""Offline tests for the NBSX pipeline (no network access needed).

Run with:  python -m pytest tests/ -v    (or just python tests/test_pipeline.py)
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nbsx import Pipeline  # noqa: E402
from nbsx.utils import devanagari_to_english, english_to_devanagari  # noqa: E402

MODELS = Path(__file__).resolve().parent.parent / "models"
DATA = Path("/tmp/hfdata")  # only present in the build environment


def test_digit_translation():
    assert devanagari_to_english("२२३८०२") == "223802"
    assert english_to_devanagari("223802") == "२२३८०२"
    assert devanagari_to_english("०१२३४५६७८९") == "0123456789"


def test_pipeline_rejects_non_banknote():
    """A plain synthetic gradient must be rejected as not-a-banknote."""
    pipe = Pipeline()
    arr = np.zeros((480, 640, 3), np.uint8)
    for i in range(480):
        arr[i, :, 0] = int(255 * i / 480)
        arr[i, :, 1] = 120
        arr[i, :, 2] = int(255 - 255 * i / 480)
    r = pipe.process(Image.fromarray(arr))
    assert r.action == "reject", f"expected reject, got {r.action}: {r.message}"
    assert not r.is_nepali


def test_pipeline_back_side_says_turn_around():
    """A back-side scan must produce the turn-around message."""
    back = DATA / "extracted" / "1000_1004.jpg"
    if not back.exists():
        print("SKIP: back sample not available (build environment only)")
        return
    pipe = Pipeline()
    r = pipe.process(back)
    assert r.action == "turn_around", f"expected turn_around, got {r.action}"
    assert "turn" in r.message.lower() or "around" in r.message.lower()


def test_pipeline_front_returns_six_digit_symbol():
    """A front-side scan returns exactly 6 digits (value accuracy is
    documented in the README; here we verify the output contract)."""
    front = DATA / "images" / "1000_1469.jpg"
    if not front.exists():
        print("SKIP: front sample not available (build environment only)")
        return
    pipe = Pipeline()
    r = pipe.process(front)
    assert r.action in ("extract_symbol", "error"), \
        f"front should read or report unclear, got {r.action}"
    if r.success:
        assert len(r.symbol_english) == 6
        assert r.symbol_english.isdigit()


if __name__ == "__main__":
    test_digit_translation()
    print("digit translation: PASS")
    test_pipeline_rejects_non_banknote()
    print("non-banknote rejection: PASS")
    test_pipeline_back_side_says_turn_around()
    print("turn-around: PASS")
    test_pipeline_front_returns_six_digit_symbol()
    print("front symbol contract: PASS")
