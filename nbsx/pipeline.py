"""NBSX — Nepali Banknote Symbol eXtractor: full inference pipeline.

Steps:
  1. Verify the image is a NEPALI banknote (reject foreign notes & photos).
  2. Determine which side is shown. The symbol (serial number) is only on
     the FRONT; a back scan returns a "turn the note around" message.
  3. Detect the Devanagari serial number(s) with YOLO.
  4. OCR the serial and return the 6-digit symbol in English numerals.

Everything runs offline on CPU.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image

from .detector import SerialDetector
from .digit_scanner import DigitScanner
from .ocr import SerialOCR
from .side import SideDetector
from .utils import load_image
from .verifier import Verifier

ERROR_NOT_BANKNOTE = (
    "This image does not appear to be a banknote at all. "
    "Please upload or scan a clear photo of a banknote."
)
ERROR_FOREIGN = (
    "This looks like a banknote, but not a Nepali one. "
    "Only Nepali banknotes (Nepal Rastra Bank) are supported."
)
ERROR_BLURRY = (
    "The image is unclear. Please retake the photo: "
    "hold the camera steady, avoid glare, and fill the frame with the note."
)
MSG_TURN_AROUND = (
    "This is the BACK of the note. The symbol (serial number) is printed "
    "on the FRONT side. Please turn the note around and scan again."
)


@dataclass
class Result:
    success: bool = False
    action: str = ""            # "extract_symbol" | "turn_around" | "reject" | "error"
    message: str = ""
    is_nepali: bool = False
    side: str = ""              # "front" | "back"
    symbol_english: str = ""    # 6 digits, e.g. "223802"
    symbol_devanagari: str = ""  # e.g. "२२३८०२"
    prefix_devanagari: str = ""
    denomination: str = ""      # best-effort
    confidence: float = 0.0
    verify_probs: dict = field(default_factory=dict)
    detections: list = field(default_factory=list)
    elapsed_ms: float = 0.0
    annotated_image: str = ""  # optional path to debug visualization


class Pipeline:
    """Offline Nepali banknote symbol extractor."""

    def __init__(self, models_dir: str | Path | None = None, verbose=False):
        self.verbose = verbose
        self.verifier = Verifier()
        self.side = SideDetector()
        self.detector = SerialDetector()
        self.ocr = SerialOCR()
        self.scanner = DigitScanner(conf=0.15)

    def _log(self, *a):
        if self.verbose:
            print(*a)

    def process(self, source) -> Result:
        t0 = time.time()
        img = load_image(source)
        img.thumbnail((1600, 1600), Image.LANCZOS)

        # ---- stage 1: verify nepali ----
        v = self.verifier.predict(img)
        self._log(f"[verify] {v.label} conf={v.confidence:.2f}")
        p_nepali = v.probs.get("nepali", 0.0)
        if p_nepali < 0.30:
            # clearly not a Nepali banknote
            if v.label == "foreign_banknote" or \
                    v.probs.get("foreign_banknote", 0) >= v.probs.get("non_banknote", 1):
                return self._finish(Result(success=False, action="reject",
                                           message=ERROR_FOREIGN, is_nepali=False,
                                           verify_probs=v.probs), t0)
            return self._finish(Result(success=False, action="reject",
                                       message=ERROR_NOT_BANKNOTE, is_nepali=False,
                                       verify_probs=v.probs), t0)
        if v.label != "nepali" and p_nepali < 0.55:
            # borderline: ambiguous image, ask for a better one
            return self._finish(Result(success=False, action="error",
                                       message=ERROR_BLURRY, is_nepali=False,
                                       verify_probs=v.probs), t0)

        # ---- stage 3 first (serials give side confirmation) ----
        # primary: tiled digit scanning (robust on real photos)
        digit_readings = self.scanner.read_serial(img)
        # serial evidence = a cluster of >=5 small digits in a row
        n_serials_seen = sum(1 for r in digit_readings if len(r.digits_ascii) >= 5)
        self._log(f"[scan] {len(digit_readings)} clusters, "
                  f"{n_serials_seen} serial-like")
        # secondary: line detector on synthetic-style imagery
        dets = self.detector.detect(img) if len(digit_readings) == 0 else []
        self._log(f"[detect] {len(dets)} serial candidates: "
                  f"{[round(d.confidence, 2) for d in dets]}")

        # a confident digit cluster is strong FRONT evidence: the back
        # never carries a serial, so override a weak "back" prediction
        strong_front = any(
            len(r.digits_ascii) >= 5 and r.confidences
            and sum(r.confidences) / len(r.confidences) > 0.35
            for r in digit_readings)

        # ---- stage 2: side ----
        sv = self.side.predict(img, n_serials_seen=max(n_serials_seen, len(dets)))
        self._log(f"[side] {sv.side} conf={sv.confidence:.2f}")
        if sv.side != "front" and not strong_front:
            return self._finish(Result(success=False, action="turn_around",
                                       message=MSG_TURN_AROUND, is_nepali=True,
                                       side="back"), t0)
        # "front" with zero serials anywhere and a weak side score is
        # more likely a misclassified back: ask to flip rather than guess
        if not strong_front and n_serials_seen == 0 and not dets \
                and sv.confidence < 0.75:
            return self._finish(Result(success=False, action="turn_around",
                                       message=MSG_TURN_AROUND, is_nepali=True,
                                       side="back"), t0)

        # ---- stage 4: read the symbol ----
        # digit-scan readings first (left-to-right clusters)
        if digit_readings:
            best_scan = digit_readings[0]
            conf = (sum(best_scan.confidences) / len(best_scan.confidences)
                    if best_scan.confidences else 0.0)
            self._log(f"[scan read] {best_scan.digits_ascii} "
                      f"(n={len(best_scan.digits_ascii)}, conf={conf:.2f})")
            if len(best_scan.digits_ascii) == 6 and conf >= 0.20:
                return self._finish(Result(
                    success=True, action="extract_symbol", is_nepali=True,
                    side="front", message=f"Symbol: {best_scan.digits_ascii}",
                    symbol_english=best_scan.digits_ascii,
                    symbol_devanagari=best_scan.digits_devanagari,
                    confidence=conf,
                    detections=[{"bbox": list(b), "conf": 0.5} for b in
                                best_scan.boxes[:8]]), t0)
        # fall back to crop-based OCR on line detections
        readings = []
        for d in dets[:3]:
            o = self.ocr.read(img, d)
            self._log(f"[ocr] {d.confidence:.2f} -> {o.symbol_english} "
                      f"(digits={o.n_digits}, conf={o.confidence:.2f}, method={o.method})")
            if o.n_digits > 0:
                readings.append(o)
        # the serial is printed twice on the front: agreement between two
        # reads is strong evidence
        best = None
        by_symbol = {}
        for o in readings:
            if o.n_digits == 6:
                by_symbol.setdefault(o.symbol_english, []).append(o)
        for sym, group in by_symbol.items():
            if len(group) >= 2:
                best = max(group, key=lambda o: o.confidence)
                best.confidence = min(1.0, 0.5 + 0.5 * best.confidence)
                break
        if best is None and by_symbol:
            best = max((o for g in by_symbol.values() for o in g),
                       key=lambda o: o.confidence)
        if best is None and readings:
            best = max(readings, key=lambda o: (o.n_digits, o.confidence))
        if best is None:
            # rotation retry: the serial may be at an unusual angle
            for extra_rot in (90, 270):
                rot = img.rotate(extra_rot, expand=True)
                dets2 = self.detector.detect(rot)
                for d in dets2[:2]:
                    o = self.ocr.read(rot, d)
                    if o.ok:
                        best = o
                        break
                if best:
                    break
        if best is None:
            return self._finish(Result(success=False, action="error",
                                       message=ERROR_BLURRY, is_nepali=True,
                                       side="front"), t0)

        return self._finish(Result(
            success=True, action="extract_symbol", is_nepali=True, side="front",
            message=f"Symbol: {best.symbol_english}",
            symbol_english=best.symbol_english,
            symbol_devanagari=best.symbol_devanagari,
            prefix_devanagari=best.prefix_devanagari,
            confidence=best.confidence,
            detections=[{"bbox": list(d.bbox), "conf": d.confidence}
                        for d in dets[:3]]), t0)

    def _finish(self, res: Result, t0) -> Result:
        res.elapsed_ms = round((time.time() - t0) * 1000, 1)
        return res

    def process_json(self, source) -> dict:
        return asdict(self.process(source))
