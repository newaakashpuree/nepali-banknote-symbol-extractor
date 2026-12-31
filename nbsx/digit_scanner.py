"""Tiled digit scanning — find and read serial digits anywhere in the image.

Uses the digit-level YOLO detector (11 classes: Devanagari digits +
prefix letter) on overlapping upscaled tiles at multiple rotations,
then clusters the detected digits into serial lines and reads them
left-to-right. This bypasses the brittle binarize+segment OCR path and
transfers to real photos because the detector was trained on realistic
faded-ink renders.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from ultralytics import YOLO

from .utils import MODEL_DIR

DEV_DIGITS = "०१२३४५६७८९"
TO_ASCII = str.maketrans(DEV_DIGITS, "0123456789")


@dataclass
class DigitHit:
    bbox: tuple[float, float, float, float]
    cls: str
    conf: float
    rot: int  # rotation the tile was run at


@dataclass
class SerialReading:
    digits_devanagari: str
    digits_ascii: str
    confidences: list = field(default_factory=list)
    boxes: list = field(default_factory=list)


class DigitScanner:
    def __init__(self, model_path=None, conf=0.18):
        model_path = model_path or (MODEL_DIR / "digit_det.pt")
        self.model = YOLO(str(model_path))
        self.conf = conf

    def scan(self, img: Image.Image, rotations=(0, 180), max_side=1300) -> list[DigitHit]:
        """Detect digit glyphs on finely-tiled, upscaled views.

        Real serial digits are ~2-3% of the image height (~13px in a
        650px photo). The detector was trained with digits at 50-130px,
        so tiles of ~160-220px are upscaled to 640 (~4x), putting the
        digits in the trained size range. Tiles overlap ~50%.
        """
        base = img.copy()
        base.thumbnail((max_side, max_side), Image.LANCZOS)
        W, H = base.size
        hits: list[DigitHit] = []
        for rot in rotations:
            view = base.rotate(rot, expand=True)
            vw, vh = view.size
            # tile geometry: width ~ 1/4 of the longest side, min 140px
            tw = max(140, int(min(vw, vh) * 0.28))
            th = max(105, int(tw * 0.75))
            stepx = max(24, tw // 2)
            stepy = max(20, th // 2)
            xs = list(range(0, max(1, vw - tw + 1), stepx))
            ys = list(range(0, max(1, vh - th + 1), stepy))
            if xs and xs[-1] + tw < vw:
                xs.append(vw - tw)
            if ys and ys[-1] + th < vh:
                ys.append(vh - th)
            for oy in ys:
                for ox in xs:
                    tile = view.crop((ox, oy, ox + tw, oy + th))
                    scale = 640 / tw
                    big = tile.resize((640, int(th * scale)), Image.LANCZOS)
                    res = self.model.predict(source=big, conf=self.conf, iou=0.15,
                                              imgsz=640, verbose=False, device="cpu")
                    for r in res:
                        if r.boxes is None:
                            continue
                        names = r.names
                        for b in r.boxes:
                            cls = names[int(b.cls[0])]
                            if cls not in DEV_DIGITS and cls != "letter":
                                continue
                            x1, y1, x2, y2 = (b.xyxy[0] / scale).tolist()
                            vx1, vy1 = x1 + ox, y1 + oy
                            bx1, by1 = self._unrotate(vx1, vy1, rot, vw, vh, W, H)
                            bx2, by2 = self._unrotate(vx1 + (x2 - x1), vy1 + (y2 - y1),
                                                      rot, vw, vh, W, H)
                            hits.append(DigitHit(
                                bbox=(min(bx1, bx2), min(by1, by2),
                                      max(bx1, bx2), max(by1, by2)),
                                cls=cls, conf=float(b.conf[0]), rot=rot))
        return hits

    @staticmethod
    def _unrotate(x, y, rot, vw, vh, W, H):
        """Map a point in the rotated view back to base image coords."""
        # PIL rotate(rot, expand=True) rotates CCW; inverse mapping
        if rot == 0:
            return x, y
        if rot == 90:
            # view = rot90CCW of base: x_v = y_b, y_v = W - x_b
            return y, W - x
        if rot == 180:
            return W - x, H - y
        if rot == 270:
            # view = rot270: x_v = H - y_b, y_v = x_b
            return H - y, x
        return x, y

    @staticmethod
    def cluster_hits(hits: list[DigitHit]) -> list[list[DigitHit]]:
        """Group digit hits into lines by proximity (same serial)."""
        if not hits:
            return []
        # greedy clustering by center distance relative to glyph size
        clusters = []
        used = [False] * len(hits)
        order = sorted(range(len(hits)), key=lambda i: -hits[i].conf)
        for i in order:
            if used[i]:
                continue
            used[i] = True
            cluster = [hits[i]]
            h_i = hits[i].bbox[3] - hits[i].bbox[1]
            for j in range(len(hits)):
                if used[j] or i == j:
                    continue
                h_j = hits[j].bbox[3] - hits[j].bbox[1]
                # same line: similar height and close horizontally
                dx = abs((hits[j].bbox[0] + hits[j].bbox[2]) / 2
                        - (hits[i].bbox[0] + hits[i].bbox[2]) / 2)
                dy = abs((hits[j].bbox[1] + hits[j].bbox[3]) / 2
                        - (hits[i].bbox[1] + hits[i].bbox[3]) / 2)
                if dy < 0.8 * max(h_i, h_j) and dx < 8 * max(h_i, h_j):
                    # also similar size
                    if 0.4 < h_j / max(1e-6, h_i) < 2.5:
                        cluster.append(hits[j])
                        used[j] = True
            if len(cluster) >= 3:
                clusters.append(cluster)
        return clusters

    @staticmethod
    def read_cluster(cluster: list[DigitHit]) -> SerialReading:
        """Read a cluster of hits left-to-right with position-grouped voting.

        The same glyph is usually detected in several overlapping tiles,
        sometimes with different class labels. Hits are grouped by
        x-position; each group votes per class (sum of confidences) and
        the winner becomes that position's glyph.
        """
        if not cluster:
            return SerialReading("", "", [], [])
        # sort by x-center
        cluster = sorted(cluster, key=lambda h: (h.bbox[0] + h.bbox[2]) / 2)
        groups: list[list[DigitHit]] = []
        for h in cluster:
            cx = (h.bbox[0] + h.bbox[2]) / 2
            w = h.bbox[2] - h.bbox[0]
            placed = False
            for g in groups:
                gcx = sum((x.bbox[0] + x.bbox[2]) / 2 for x in g) / len(g)
                gw = max(x.bbox[2] - x.bbox[0] for x in g)
                if abs(cx - gcx) < 0.6 * max(1.0, gw):
                    # require vertical overlap too (avoid merging rows)
                    gy1 = min(x.bbox[1] for x in g); gy2 = max(x.bbox[3] for x in g)
                    if h.bbox[1] < gy2 and h.bbox[3] > gy1:
                        g.append(h)
                        placed = True
                        break
            if not placed:
                groups.append([h])
        # vote per group
        out_cls, out_conf, out_boxes = [], [], []
        for g in groups:
            votes: dict[str, float] = {}
            for h in g:
                votes[h.cls] = votes.get(h.cls, 0.0) + h.conf
            win = max(votes, key=votes.get)
            out_cls.append(win)
            out_conf.append(votes[win] / len(g))
            out_boxes.append(tuple(np.mean([h.bbox[i] for h in g]) for i in range(4)))
        digits = "".join(c for c in out_cls if c in DEV_DIGITS)
        digit_confs = [c for c, cl in zip(out_conf, out_cls) if cl in DEV_DIGITS]
        return SerialReading(
            digits_devanagari=digits,
            digits_ascii=digits.translate(TO_ASCII),
            confidences=digit_confs,
            boxes=[b for b, cl in zip(out_boxes, out_cls) if cl in DEV_DIGITS],
        )

    def read_serial(self, img: Image.Image) -> list[SerialReading]:
        hits = self.scan(img)
        # Serial digits are small: ~2-3.5% of the image height. Large
        # Devanagari numerals (the denomination printed in the corners,
        # e.g. १०००) are NOT serials — filter by relative glyph height.
        W, H = img.size
        max_h = 0.055 * H
        small = [h for h in hits if (h.bbox[3] - h.bbox[1]) <= max_h]
        clusters = self.cluster_hits(small)
        readings = [self.read_cluster(c) for c in clusters]
        readings = [r for r in readings if len(r.digits_ascii) >= 3]
        readings.sort(key=lambda r: (len(r.digits_ascii) == 6,
                                     len(r.digits_ascii),
                                     np.mean(r.confidences) if r.confidences else 0),
                      reverse=True)
        return readings
