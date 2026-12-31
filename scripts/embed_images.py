#!/usr/bin/env python3
"""Extract deep embeddings for all images using YOLOv8n backbone.

For rotation robustness each image is embedded at 4 cardinal rotations;
the per-image descriptor is the mean of the 4 rotation embeddings
(so a note shot at 0/90/180/270 aligns with its canonical version).
"""
import glob
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

IMAGES = sys.argv[1] if len(sys.argv) > 1 else "/tmp/hfdata/images"
BATCH = int(sys.argv[2]) if len(sys.argv) > 2 else 16

m = YOLO("yolov8n.pt")
net = m.model.eval()
backbone = torch.nn.Sequential(*list(net.model.children())[:10])  # Conv..SPPF
for p in backbone.parameters():
    p.requires_grad_(False)

device = "cpu"
files = sorted(glob.glob(os.path.join(IMAGES, "*.jpg")))
print(len(files), "images")


def prep(img):
    x = img.resize((256, 256), Image.LANCZOS)
    a = np.asarray(x, dtype=np.float32) / 255.0
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return a.transpose(2, 0, 1)


def embed_batch(tensors):
    with torch.no_grad():
        f = backbone(tensors)  # (B, C, H, W)
        f = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)  # (B, C)
    return f.numpy().astype(np.float32)


def rotations(t):
    return [t, torch.flip(t, dims=[3]).transpose(2, 3).contiguous(),
            torch.flip(t, dims=[2, 3]).contiguous(),
            torch.flip(t, dims=[2]).transpose(2, 3).contiguous()]


E = np.zeros((len(files), 256), dtype=np.float32)
t0 = time.time()
for i in range(0, len(files), BATCH):
    batch_files = files[i:i + BATCH]
    pil_imgs = [Image.open(f).convert("RGB") for f in batch_files]
    acc = np.zeros((len(pil_imgs), 256), dtype=np.float32)
    for r in range(4):
        imgs = [prep(im.rotate(90 * r, expand=False)) for im in pil_imgs]
        x = torch.stack([torch.from_numpy(a) for a in imgs])
        acc += embed_batch(x)
    E[i:i + len(pil_imgs)] = acc / 4.0
    if (i // BATCH) % 20 == 0:
        el = time.time() - t0
        print(f"  {i}/{len(files)} ({el:.0f}s)", flush=True)

names = np.array([os.path.basename(f) for f in files])
np.savez_compressed("/tmp/hfdata/deep_emb.npz", E=E, files=names)
print("saved", E.shape, f"{time.time()-t0:.0f}s")
