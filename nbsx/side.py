"""Stage 2 — front/back side detection for Nepali banknotes.

The symbol (serial number) is printed only on the FRONT of Nepali
banknotes. When the back is scanned we ask the user to turn the note
around.

Method: the image is embedded with a YOLOv8n backbone at 4 cardinal
rotations; a logistic regression on the per-rotation embeddings decides
front/back, aggregated across rotations. The serial detector provides
confirmation (a front usually has detectable serials).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from .utils import MODEL_DIR


@dataclass
class SideVerdict:
    side: str            # "front" | "back"
    confidence: float
    n_serials_seen: int  # confirmation from the serial detector


class _Backbone:
    """Shared YOLOv8n backbone used for embedding extraction."""

    def __init__(self, model_path: Path | None = None):
        model_path = Path(model_path or MODEL_DIR / "backbone_emb.pt")
        yolo = YOLO(str(model_path))
        self.net = torch.nn.Sequential(*list(yolo.model.model.children())[:10]).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def embed4(self, img: Image.Image) -> np.ndarray:
        """Embeddings at 4 cardinal rotations: shape (4, 256)."""
        outs = []
        with torch.no_grad():
            for r in range(4):
                x = img.rotate(90 * r, expand=False).resize((256, 256), Image.LANCZOS)
                a = np.asarray(x, dtype=np.float32) / 255.0
                a = (a - self.MEAN) / self.STD
                t = torch.from_numpy(a.transpose(2, 0, 1))[None]
                f = torch.nn.functional.adaptive_avg_pool2d(
                    self.net(t), 1).flatten(1)
                outs.append(f[0].numpy())
        return np.stack(outs)


_BACKBONE: _Backbone | None = None


def get_backbone() -> _Backbone:
    global _BACKBONE
    if _BACKBONE is None:
        _BACKBONE = _Backbone()
    return _BACKBONE


class SideDetector:
    """Front/back classifier: LR on rotation-specific embeddings.

    The logistic regression is stored as plain weights
    (models/side_lr.json), so inference needs no scikit-learn install.
    """

    def __init__(self, lr_path: Path | None = None):
        lr_path = Path(lr_path or MODEL_DIR / "side_lr.json")
        with open(lr_path) as f:
            m = json.load(f)
        self.coef = np.asarray(m["coef"], np.float64)   # (256,)
        self.intercept = float(m["intercept"])          # class 1 = front
        self.backbone = get_backbone()

    def probs(self, img: Image.Image) -> dict:
        """Aggregate front probability across the 4 rotations."""
        E4 = self.backbone.embed4(img)
        z = np.clip(E4 @ self.coef + self.intercept, -60.0, 60.0)
        probs = 1.0 / (1.0 + np.exp(-z))  # P(front) per rotation
        # aggregate: mean + max blend (robust to a bad rotation view)
        agg = 0.5 * float(probs.mean()) + 0.5 * float(probs.max())
        return {"front": agg, "back": 1.0 - agg}

    def predict(self, img: Image.Image, n_serials_seen: int = 0) -> SideVerdict:
        pr = self.probs(img)
        side = "front" if pr["front"] >= 0.5 else "back"
        conf = pr[side]
        # confirmation: a front with serials detected is very confident;
        # a "front" with zero serials and a close margin is suspicious.
        if side == "front" and n_serials_seen == 0 and pr["back"] > 0.4:
            return SideVerdict("back", pr["back"], 0)
        if side == "back" and n_serials_seen > 0 and pr["front"] > 0.4:
            return SideVerdict("front", pr["front"], n_serials_seen)
        return SideVerdict(side, conf, n_serials_seen)
