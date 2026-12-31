# NBSX model weights

The NBSX pipeline needs the following files in `models/` (relative to the
repository root). The `.pt` weights are **distributed outside git**
(bundled in the project release zip) — copy them into `models/` to run the
pipeline. Verify each file against its SHA-256 checksum.

| File | Size (bytes) | SHA-256 | Used by |
|---|---|---|---|
| `backbone_emb.pt` | 6549796 | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` | Stage 2 — front/back embeddings |
| `digit_det.pt` | 6475498 | `40cd9c0ec0b8f8e3f7bbb75fb93f06bfb0cfb9452730e0b194898ac6131cd865` | Stage 3 — digit scanner (YOLOv8n, 11 classes) |
| `serial_det.pt` | 6465514 | `6f209b86e8d27e85a3f4bf86272358b3f096af6603e77eda3174503e56136766` | Stage 3 — serial-line detector (fallback) |
| `glyph_cnn.pt` | 1105426 | `4e3d2cb89a34bd88882616fae66381d53ffc126b6c3e317075e252ff6e20463b` | Stage 4 — glyph classifier (fallback OCR) |
| `verifier_cnn.pt` | 1614027 | `d190d8b2cd74b17cd9cef7af3a4877b808393cf5308329b321205005c1f43671` | Stage 1 — Nepali/foreign/non-banknote verifier |

The small text files (`side_lr.json`, `glyph_classes.json`,
`verifier_classes.json`) are committed in this directory, so a plain
clone already contains them. `side_lr.json` holds the front/back
logistic-regression weights as plain JSON — no scikit-learn install is
needed at inference time.

## Verifying

```bash
python - <<'EOF'
import hashlib, os
expected = {
    "backbone_emb.pt": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    "digit_det.pt": "40cd9c0ec0b8f8e3f7bbb75fb93f06bfb0cfb9452730e0b194898ac6131cd865",
    "serial_det.pt": "6f209b86e8d27e85a3f4bf86272358b3f096af6603e77eda3174503e56136766",
    "glyph_cnn.pt": "4e3d2cb89a34bd88882616fae66381d53ffc126b6c3e317075e252ff6e20463b",
    "verifier_cnn.pt": "d190d8b2cd74b17cd9cef7af3a4877b808393cf5308329b321205005c1f43671",
    "side_lr.json": "70981dbce79e6ca3ed4ea15bacfc586679e505ebd1a3a0150967c7cba509b9e4",
}
for name, want in expected.items():
    p = os.path.join("models", name)
    if not os.path.exists(p):
        print(f"MISSING {name}")
        continue
    got = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(f"{'OK ' if got == want else 'BAD'} {name}")
EOF
```

## Retraining instead of downloading

Every weight file can be regenerated locally with the scripts in
[`scripts/`](../scripts) (CPU only) — see the "How it was built" section of
the main [README](../README.md). The front/back logistic regression is
written as plain JSON by `scripts/train_side_lr.py`.
