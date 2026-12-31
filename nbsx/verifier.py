"""Stage 1 — Nepali banknote verifier.

A small CNN that classifies an image as:
  nepali | foreign_banknote | non_banknote

Orientation-robust (trained with cardinal rotations + flips), so a single
forward pass is enough regardless of how the note was scanned.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .utils import MODEL_DIR, load_json


class VerifyNet(nn.Module):
    """Must match scripts/train_verifier_fast.py exactly."""

    def __init__(self, n_cls: int = 3):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_cls))

    def forward(self, x):
        return self.head(self.body(x))


@dataclass
class Verdict:
    label: str
    confidence: float
    probs: dict


class Verifier:
    """Nepali-banknote verifier."""

    def __init__(self, model_path: Path | None = None,
                 classes_path: Path | None = None, device: str = "cpu"):
        model_path = Path(model_path or MODEL_DIR / "verifier_cnn.pt")
        classes_path = Path(classes_path or MODEL_DIR / "verifier_classes.json")
        self.classes = load_json(classes_path)
        self.net = VerifyNet(len(self.classes))
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.net.eval()
        self.device = device

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def _prep(self, img: Image.Image) -> torch.Tensor:
        x = img.resize((128, 128), Image.LANCZOS)
        a = np.asarray(x, dtype=np.float32) / 255.0
        a = (a - self.MEAN) / self.STD
        return torch.from_numpy(a.transpose(2, 0, 1))[None]

    def predict(self, img: Image.Image) -> Verdict:
        with torch.no_grad():
            logits = self.net(self._prep(img))[0]
            probs = torch.softmax(logits, dim=0).numpy()
        i = int(probs.argmax())
        return Verdict(label=self.classes[i], confidence=float(probs[i]),
                       probs={c: float(p) for c, p in zip(self.classes, probs)})
