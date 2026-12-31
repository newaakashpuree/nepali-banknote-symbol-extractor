"""Stage 4 — serial OCR: crop → deskew → segment → classify digits.

The symbol (serial number) on Nepali banknotes is printed in Devanagari:
a 1–3 letter prefix followed by 6 digits. This module localises the
digits, classifies each glyph with the glyph CNN, and returns the 6-digit
symbol in both Devanagari and English numerals.

Designed to be robust: multiple binarization strategies (red ink /
dark ink), PCA deskew of the glyph line, component filtering, and a
6-digit consistency requirement with fallbacks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from pathlib import Path

from .utils import MODEL_DIR, load_json


class GlyphNet(nn.Module):
    """Must match scripts/train_glyph_cnn.py exactly."""

    def __init__(self, n_cls: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4, 256), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(256, n_cls))

    def forward(self, x):
        return self.head(self.features(x))


@dataclass
class OCRResult:
    symbol_devanagari: str = ""        # e.g. "२२३८०२"
    symbol_english: str = ""           # e.g. "223802"
    prefix_devanagari: str = ""        # e.g. "ख.स"
    raw_chars: str = ""                # everything classified, in order
    confidence: float = 0.0
    n_digits: int = 0
    method: str = ""                   # which binarization worked
    glyph_boxes: list = field(default_factory=list)
    ok: bool = False


class SerialOCR:
    def __init__(self, model_path=None, classes_path=None, digit_yolo_path=None):
        model_path = model_path or (MODEL_DIR / "glyph_cnn.pt")
        classes_path = classes_path or (MODEL_DIR / "glyph_classes.json")
        self.classes = load_json(classes_path)
        self.net = GlyphNet(len(self.classes))
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.net.eval()
        self.digit_classes = [c for c in self.classes if c in "०१२३४५६७८९"]
        # classes that mean "a Devanagari letter (prefix)" vs "noise"
        self.letter_classes = {c for c in self.classes
                                if c not in "०१२३४५६७८९" and c != "junk"}
        # digit-level YOLO detector (preferred strategy when present)
        self.digit_yolo = None
        dy = digit_yolo_path or (MODEL_DIR / "digit_det.pt")
        if Path(dy).exists():
            try:
                from ultralytics import YOLO
                self.digit_yolo = YOLO(str(dy))
            except Exception:
                self.digit_yolo = None

    def _read_digit_yolo(self, crop):
        """Read the serial with the digit-level YOLO detector."""
        if self.digit_yolo is None:
            return None
        W, H = crop.size
        scale = 640 / max(W, H)
        big = (crop.resize((int(W * scale), int(H * scale)), Image.LANCZOS)
               if scale > 1 else crop)
        r = self.digit_yolo.predict(source=big, conf=0.25, iou=0.3, imgsz=448,
                                    verbose=False, device="cpu")
        found = []
        for res in r:
            if res.boxes is None:
                continue
            names = res.names
            for b in res.boxes:
                cls = names[int(b.cls[0])]
                if cls not in "०१२३४५६७८९" and cls != "letter":
                    continue
                x1, y1, x2, y2 = (b.xyxy[0] / scale).tolist()
                found.append((x1, cls, float(b.conf[0])))
        if not found:
            return None
        found.sort(key=lambda t: t[0])
        digits = "".join(c for _, c, _ in found if c in "०१२३४५६७८९")
        letters = "".join(c for _, c, _ in found if c == "letter")
        conf = float(np.mean([f for _, _, f in found]))
        return OCRResult(
            symbol_devanagari=digits,
            symbol_english=digits.translate(str.maketrans("०१२३४५६७८९", "0123456789")),
            prefix_devanagari="letters" if letters else "",
            raw_chars="".join(c for _, c, _ in found),
            confidence=conf,
            n_digits=len(digits),
            method="digit_yolo",
            ok=len(digits) == 6,
        )

    # ---------- preprocessing ----------

    def _crop(self, img: Image.Image, bbox, padx=0.5, pady=0.25):
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        px, py = w * padx, h * pady
        W, H = img.size
        box = (max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py))
        return img.crop(box)

    def _masks(self, crop_rgb: np.ndarray):
        """Yield candidate binary masks (ink=255)."""
        img = crop_rgb
        # 1) red ink: strong R, weak G/B
        r = img[:, :, 0].astype(np.int16)
        g = img[:, :, 1].astype(np.int16)
        b = img[:, :, 2].astype(np.int16)
        red = ((r - np.maximum(g, b)) > 35) & (r > 70)
        dark = (img.max(axis=2).astype(np.int16) < 100)
        # 2) Otsu on grayscale
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # 3) adaptive threshold
        ad = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 25, 10)
        m_red = (red * 255).astype(np.uint8)
        m_dark = (dark * 255).astype(np.uint8)
        yield "red", m_red
        yield "dark", m_dark
        yield "otsu", otsu
        yield "adaptive", ad
        # 4) red OR dark
        yield "red|dark", np.maximum(m_red, m_dark)

    def _deskew(self, mask: np.ndarray) -> np.ndarray:
        """Rotate mask so the text line is horizontal (PCA on ink pixels)."""
        ys, xs = np.nonzero(mask)
        if len(xs) < 30:
            return mask
        pts = np.stack([xs, ys], 1).astype(np.float64)
        pts -= pts.mean(0)
        cov = pts.T @ pts / len(pts)
        evals, evecs = np.linalg.eigh(cov)
        main = evecs[:, -1]
        angle = np.degrees(np.arctan2(main[1], main[0]))
        # restrict to +-45 deg: text direction sign ambiguity
        while angle > 45:
            angle -= 90
        while angle < -45:
            angle += 90
        if abs(angle) < 2:
            return mask
        h, w = mask.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)

    def _tighten_rows(self, mask: np.ndarray) -> np.ndarray:
        """Crop mask vertically to the dominant text row band.

        Detector boxes can be loose; the serial line then occupies a
        small fraction of the crop and per-glyph filters misbehave. This
        finds the horizontal band containing the most structured ink and
        crops to it.
        """
        h, w = mask.shape
        rows = (mask > 0).sum(axis=1).astype(np.float32)
        if rows.max() == 0:
            return mask
        # smooth with a small kernel
        k = max(3, h // 30) | 1
        kernel = np.ones(k) / k
        sm = np.convolve(rows, kernel, mode="same")
        thr = sm.max() * 0.18
        on = sm > thr
        # find the widest contiguous on-band
        best = (0, h)
        i = 0
        while i < h:
            if on[i]:
                j = i
                while j < h and on[j]:
                    j += 1
                if j - i > best[1] - best[0]:
                    best = (i, j)
                i = j
            else:
                i += 1
        y1, y2 = best
        if y2 - y1 < h * 0.15:  # band too small — keep original
            return mask
        pad = int((y2 - y1) * 0.25)
        return mask[max(0, y1 - pad):min(h, y2 + pad), :]

    def _components(self, mask: np.ndarray):
        """Connected components that look like glyphs (median-filtered)."""
        h, w = mask.shape
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        raw = []
        for i in range(1, n):
            x, y, bw, bh, a = stats[i]
            if a < 8 or bh < 4 or bw < 2:
                continue
            if bw > w * 0.6:
                continue  # giant blob = failure
            raw.append((x, y, x + bw, y + bh, a, bh))
        if not raw:
            return []
        # filter by median glyph height: digits of a serial share height
        heights = sorted(r[5] for r in raw)
        med = heights[len(heights) // 2]
        keep = []
        for r in raw:
            x1, y1, x2, y2, a, bh = r
            if 0.45 * med <= bh <= 2.6 * med:
                keep.append((x1, y1, x2, y2, a))
        keep.sort(key=lambda b: b[0])
        # merge only fragments of the SAME glyph: strong horizontal
        # overlap (a glyph split by noise), never adjacent digits
        merged = []
        for b in keep:
            if merged:
                px1, py1, px2, py2, _ = merged[-1]
                x_overlap = min(px2, b[2]) - max(px1, b[0])
                min_w = min(px2 - px1, b[2] - b[0])
                if x_overlap > 0.45 * max(1.0, min_w):
                    merged[-1] = (min(px1, b[0]), min(py1, b[1]),
                                   max(px2, b[2]), max(py2, b[3]), 0)
                    continue
            merged.append(list(b))
        return [tuple(b) for b in merged]

    def _classify_glyph(self, mask: np.ndarray, box) -> tuple[str, float]:
        x1, y1, x2, y2, _ = box
        pad = max(1, int(0.08 * (y2 - y1)))
        y1p, y2p = max(0, y1 - pad), min(mask.shape[0], y2 + pad)
        x1p, x2p = max(0, x1 - pad), min(mask.shape[1], x2 + pad)
        g = mask[y1p:y2p, x1p:x2p]
        H = W = 64
        gh, gw = g.shape
        if gh == 0 or gw == 0:
            return "?", 0.0
        s = min(H * 0.86 / gh, W * 0.86 / gw)
        rg = cv2.resize(g, (max(1, int(gw * s)), max(1, int(gh * s))),
                        interpolation=cv2.INTER_AREA)
        # training images are dark-ink-on-light-background; masks are
        # light-ink-on-dark — invert to match training polarity
        rg = 255 - rg
        canvas = np.full((H, W), 255.0, np.float32)
        oy = (H - rg.shape[0]) // 2
        ox = (W - rg.shape[1]) // 2
        canvas[oy:oy + rg.shape[0], ox:ox + rg.shape[1]] = rg.astype(np.float32)
        x = torch.from_numpy(canvas / 255.0)[None, None]
        with torch.no_grad():
            logits = self.net(x)[0]
            p = torch.softmax(logits, 0)
        i = int(p.argmax())
        return self.classes[i], float(p[i])

    def _column_boxes(self, mask: np.ndarray):
        """Segment glyphs by column projection (vertical whitespace gaps)."""
        h, w = mask.shape
        cols = (mask > 0).sum(axis=0)
        thr = max(1, int(h * 0.02))
        on = cols > thr
        runs = []
        i = 0
        while i < w:
            if on[i]:
                j = i
                while j < w and on[j]:
                    j += 1
                if j - i >= 2:
                    runs.append((i, j))
                i = j
            else:
                i += 1
        # merge runs separated by tiny gaps (broken strokes)
        merged = []
        for r in runs:
            if merged and r[0] - merged[-1][1] <= 1:
                merged[-1] = (merged[-1][0], r[1])
            else:
                merged.append(list(r))
        # boxes from runs, trimmed vertically
        boxes = []
        for x1, x2 in merged:
            strip = mask[:, x1:x2]
            rows = (strip > 0).sum(axis=1)
            nz = np.nonzero(rows > 0)[0]
            if len(nz) == 0:
                continue
            y1, y2 = nz[0], nz[-1] + 1
            if (y2 - y1) < 3 or (x2 - x1) < 2:
                continue
            boxes.append((x1, int(y1), x2, int(y2), 0))
        return boxes

    def _read_mask(self, mask: np.ndarray):
        mask = self._deskew(mask)
        # clean small noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                np.ones((2, 2), np.uint8))
        mask = self._tighten_rows(mask)
        results = []

        # strategy 1: column projection
        col_boxes = self._column_boxes(mask)
        if len(col_boxes) >= 4:
            chars, confs = [], []
            for b in col_boxes:
                c, cf = self._classify_glyph(mask, b)
                chars.append(c)
                confs.append(cf)
            results.append(("".join(chars), float(np.mean(confs)), col_boxes, "cols"))

        # strategy 2: connected components
        cc_boxes = self._components(mask)
        if len(cc_boxes) >= 4:
            chars, confs = [], []
            for b in cc_boxes:
                c, cf = self._classify_glyph(mask, b)
                chars.append(c)
                confs.append(cf)
            results.append(("".join(chars), float(np.mean(confs)), cc_boxes, "cc"))

        if not results:
            sw = self._sliding_window(mask)
            if sw is not None:
                results.append((sw[0], sw[1], sw[2], "sw"))

        def score(r):
            n = sum(1 for c in r[0] if c in "०१२३४५६७८९")
            return (n == 6, n, r[1])

        results.sort(key=score, reverse=True)
        return results[0] if results else None

    def _sliding_window(self, mask: np.ndarray):
        """Classify overlapping windows along the text line.

        Used when connected components fail (touching glyphs, broken
        strokes): slides a tall window, keeps per-position best class,
        then merges consecutive duplicates.
        """
        h, w = mask.shape
        cols = mask.sum(axis=0)
        nz = np.nonzero(cols > 0)[0]
        if len(nz) < 20:
            return None
        x0, x1 = nz[0], nz[-1]
        win = max(12, int(h * 0.6))
        step = max(3, win // 6)
        predictions = []
        for x in range(x0, x1 - win + 1, step):
            g = mask[:, x:x + win]
            box = (x, 0, x + win, h, g.sum())
            c, cf = self._classify_glyph(mask, box)
            if cf > 0.5:
                predictions.append((x, c, cf))
        if not predictions:
            return None
        merged = []  # list of [class, best_conf]
        for x, c, cf in predictions:
            if merged and merged[-1][0] == c:
                merged[-1][1] = max(merged[-1][1], cf)
            else:
                merged.append([c, cf])
        text = "".join(m[0] for m in merged)
        conf = float(np.mean([m[1] for m in merged]))
        return text, conf, []

    # ---------- public ----------

    def read(self, img: Image.Image, detection) -> OCRResult:
        crop = self._crop(img, detection.bbox)
        # upscale small crops
        if crop.width < 200:
            scale = 220 / crop.width
            crop = crop.resize((220, int(crop.height * scale)), Image.LANCZOS)
        # strategy 0: digit-level YOLO (most robust when available)
        dy = self._read_digit_yolo(crop)
        if dy is not None and dy.ok:
            return dy
        arr = np.asarray(crop.convert("RGB"))
        candidates: list[OCRResult] = []
        if dy is not None:
            candidates.append(dy)
        for method, mask in self._masks(arr):
            # sanity: a mask covering the whole crop means binarization failed
            cov = float((mask > 0).mean())
            if cov > 0.6 or cov < 0.002:
                continue
            r = self._read_mask(mask)
            if r is None:
                continue
            text, conf, boxes, seg = r
            # drop junk-classified glyphs
            clean = text.replace("junk", "")
            digits = [c for c in clean if c in "०१२३४५६७८९"]
            letters = [c for c in clean if c in self.letter_classes] if self.letter_classes else \
                      [c for c in clean if c not in "०१२३४५६७८९" and c != "junk"]
            res = OCRResult(
                symbol_devanagari="".join(digits),
                symbol_english="".join(digits).translate(
                    str.maketrans("०१२३४५६७८९", "0123456789")),
                prefix_devanagari="".join(letters),
                raw_chars=clean,
                confidence=conf,
                n_digits=len(digits),
                method=f"{method}/{seg}",
                glyph_boxes=boxes,
                ok=len(digits) == 6,
            )
            candidates.append(res)
        if not candidates:
            return OCRResult()
        # prefer: exactly 6 digits, then high digit-fraction, then confidence
        def score(r: OCRResult):
            return (r.n_digits == 6, r.n_digits, r.confidence)
        candidates.sort(key=lambda r: score(r), reverse=True)
        return candidates[0]
