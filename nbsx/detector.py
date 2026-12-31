"""Stage 3 — serial number detection with YOLOv8 (tiled inference).

Detects Devanagari serial lines (prefix letters + 6 digits) on the front
of Nepali banknotes. Serials are SMALL (~2–3% of image height), so the
image is processed as overlapping upscaled tiles (slicing-aided
inference) and detections are mapped back to full-image coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from .utils import MODEL_DIR


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1,y1,x2,y2 pixels
    confidence: float


class SerialDetector:
    """YOLO serial detector with slicing-aided (tiled) inference."""

    def __init__(self, model_path: Path | None = None,
                 conf: float = 0.15, iou: float = 0.35):
        model_path = Path(model_path or MODEL_DIR / "serial_det.pt")
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.iou = iou

    def _detect_tile(self, img: Image.Image, ox: int, oy: int,
                     conf: float) -> list[Detection]:
        out = []
        results = self.model.predict(source=img, conf=conf, iou=self.iou,
                                      imgsz=640, verbose=False, device="cpu")
        for r in results:
            if r.boxes is None:
                continue
            for b in r.boxes:
                xyxy = b.xyxy[0].tolist()
                out.append(Detection(
                    bbox=(xyxy[0] + ox, xyxy[1] + oy, xyxy[2] + ox, xyxy[3] + oy),
                    confidence=float(b.conf[0])))
        return out

    def detect(self, img: Image.Image, conf: float | None = None,
               tiled: bool = True) -> list[Detection]:
        """Detect serial lines. Tiled mode splits the image into overlapping
        halves upscaled to ~640px, which matches the serial size seen in
        training and greatly improves small-object recall."""
        conf = self.conf if conf is None else conf
        if not tiled or img.width < 500:
            return sorted(self._detect_tile(img, 0, 0, conf),
                          key=lambda d: -d.confidence)[:4]
        W, H = img.size
        dets: list[Detection] = []
        # 2x2 overlapping tiles (50% overlap)
        tw, th = int(W * 0.6), int(H * 0.6)
        for oy in (0, H - th):
            for ox in (0, W - tw):
                tile = img.crop((ox, oy, ox + tw, oy + th))
                scale = 640 / max(tile.size)
                if scale > 1.0:
                    tile = tile.resize((int(tile.width * scale),
                                        int(tile.height * scale)), Image.LANCZOS)
                rs = self._detect_tile(tile, 0, 0, conf)
                # map back
                for d in rs:
                    x1, y1, x2, y2 = d.bbox
                    dets.append(Detection(
                        bbox=(x1 / scale + ox, y1 / scale + oy,
                              x2 / scale + ox, y2 / scale + oy),
                        confidence=d.confidence))
        # deduplicate overlapping detections from adjacent tiles (NMS)
        dets.sort(key=lambda d: -d.confidence)
        kept: list[Detection] = []
        for d in dets:
            if all(self._iou(d.bbox, k.bbox) < 0.4 for k in kept):
                kept.append(d)
        return kept[:4]

    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix = max(0, min(ax2, bx2) - max(ax1, bx1))
        iy = max(0, min(ay2, by2) - max(ay1, by1))
        inter = ix * iy
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter)
