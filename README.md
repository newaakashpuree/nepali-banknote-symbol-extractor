# NBSX — Nepali Banknote Symbol Extractor

**An offline AI pipeline that verifies Nepali banknotes, checks which side is showing, and reads the 6-digit Devanagari serial number ("symbol"), returning it in English numerals.**

Give it any scanned or photographed banknote and NBSX answers three questions:

1. **Is this a Nepali banknote?** — foreign banknotes and non-banknote photos are rejected with a clear message.
2. **Which side is showing?** — the symbol is printed on the **front** only. If the back is scanned, NBSX tells you to *"turn the note around"* instead of guessing.
3. **What is the symbol?** — the Devanagari serial (e.g. `ख.स २२३८०२`) is located, read, and returned as six English digits: `223802`.

Runs **fully offline on CPU** — no API calls, no cloud services, no internet after installation.

---

## ⚠️ Honest performance summary

This project was trained on the open
[34data/nepali-currency-dataset](https://huggingface.co/datasets/34data/nepali-currency-dataset)
(8,000 photos, no serial-number labels) plus synthetic data. Real serial
labels had to be bootstrapped, and that turned out to be the hard part —
see *How it was built* below. Measured end-to-end on held-out evaluation
sets (synthetic serials composited onto real note photos):

| Stage | Metric | Result |
|---|---|---|
| Nepali verification | recall on Nepali notes | **90%** |
| Nepali verification | rejection of foreign / non-banknotes | **55–77%** * |
| Side detection (front/back) | accuracy | **55–79%** * |
| Symbol reading | exact 6-digit match (clean, upright scan) | **8%** |
| Symbol reading | per-digit accuracy (clean, upright scan) | ~60–70% |
| Latency per image | CPU (2 cores) | **5–7 s** |

\* 55% on degraded/rotated evaluation images, 77–79% on clean photos.

**In plain words: the verification and turn-around logic work well; the
symbol reader locates the serial reliably but frequently misreads
individual digits.** When NBSX is not confident it returns an
"image unclear" result instead of guessing a wrong number — by design.
The most promising path to better digit accuracy is a few hundred
real notes with human-verified serial labels (see *Improving the
models*).

## How it works

```
              ┌────────────────────────────────────────────────────┐
 input image  │ Stage 1 · VERIFIER (TinyNet CNN)                     │
 (scan/photo) │   nepali / foreign banknote / not a banknote         │
              └────────────┬───────────────────────────────────────┘
                           │ nepali only
              ┌────────────▼───────────────────────────────────────┐
              │ Stage 2 · SIDE (backbone embeddings + logistic     │
              │ regression, serial confirmation)                    │
              │   front → continue          back → "TURN AROUND"    │
              └────────────┬───────────────────────────────────────┘
                           │ front
              ┌────────────▼───────────────────────────────────────┐
              │ Stage 3 · DIGIT SCANNER (YOLOv8, 11 classes)         │
              │   sliding-aided inference: overlapping tiles        │
              │   upscaled ~4x, at 0°/180°, position-grouped voting  │
              └────────────┬───────────────────────────────────────┘
                           │ digit clusters
              ┌────────────▼───────────────────────────────────────┐
              │ Stage 4 · READ (left-to-right, 6-digit rule,         │
              │ dual-serial agreement, crop-OCR fallback)            │
              └────────────────────────────────────────────────────┘
```

**Models** (all in `models/`, ~40 MB total — see [`models/README.md`](models/README.md)):

| File | What it does |
|---|---|
| `verifier_cnn.pt` | TinyNet 3-class: Nepali / foreign banknote / non-banknote |
| `side_lr.json` + `backbone_emb.pt` | front/back via YOLOv8n backbone embeddings + logistic regression |
| `digit_det.pt` | YOLOv8n, 11 classes: `०१२३४५६७८९` + prefix-letter |
| `serial_det.pt` | YOLOv8n, 1 class: serial line (fallback path) |
| `glyph_cnn.pt` | glyph classifier for the crop-OCR fallback |

## Installation

Python 3.9+, CPU only, ~4 GB RAM recommended:

```bash
git clone https://github.com/newaakashpuree/nepali-banknote-symbol-extractor.git
cd nepali-banknote-symbol-extractor

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then add the trained model weights to `models/` — see
[`models/README.md`](models/README.md) for the file list, SHA-256 checksums
and how to obtain them (the weights are distributed outside git because
of their size).

## Usage

### Command line

```bash
# read the symbol from a scanned note
python -m nbsx scan.jpg

# several images, machine-readable JSON output
python -m nbsx --json scan1.jpg scan2.jpg

# save debug images with the detected serial boxed in red
python -m nbsx --annotated out_dir scan.jpg
```

Output on a front-side scan:

```
OK scan.jpg  symbol=223802  (devanagari २२३८०२)
```

When the **back** of the note is scanned:

```
-- scan.jpg  [TURN AROUND] This is the BACK of the note. The symbol (serial
   number) is printed on the FRONT side. Please turn the note around and scan again.
```

When something else is scanned:

```
-- scan.jpg  [REJECTED] This looks like a banknote, but not a Nepali one.
   Only Nepali banknotes (Nepal Rastra Bank) are supported.
```

### Python API

```python
from nbsx import Pipeline

pipe = Pipeline()
result = pipe.process("scan.jpg")

if result.success:
    print(result.symbol_english)      # "223802" (exactly 6 digits)
elif result.action == "turn_around":
    print(result.message)             # ask the user to flip the note
else:
    print(result.message)             # rejection / unclear-image reason
```

Full result fields: `success`, `action` (`extract_symbol` / `turn_around` /
`reject` / `error`), `message`, `is_nepali`, `side`, `symbol_english`,
`symbol_devanagari`, `confidence`, `detections`, `elapsed_ms`.

More examples in [`examples/`](examples/) — single image, and a batch
scanner with a JSON report.

### The 6-digit rule

Nepali banknote symbols are printed as **prefix letters + 6 Devanagari
digits** (e.g. `ख.स २२३८०२`). NBSX returns only the **6 digits** in
English numerals. Readings that do not produce exactly six digits are
retried with alternate strategies (dual-serial agreement, rotated
scans, crop-OCR fallback) and, if still inconsistent, reported as
unclear rather than guessed.

## How it was built (reproducibly)

All training is scripted in [`scripts/`](scripts/) and runs on CPU:

1. **Download the dataset** — `scripts/download_dataset.py` pulls the
   8,000-image parquet from HuggingFace via the datasets-server API.
2. **Collect negatives** — `scripts/collect_negatives.py` gathers
   foreign-banknote and non-banknote photos via web image search;
   `scripts/clean_negatives_v2.py` filters them (embedding-similarity
   ceiling + stock-watermark detection).
3. **Label sides** — `scripts/label_sides.py` /
   `scripts/relabel_sides_v2.py` label front/back with a vision LLM
   (individually-checked protocol; grid labeling proved unreliable).
4. **Synthetic serials** — `scripts/gen_synthetic.py`,
   `scripts/gen_digit_yolo_data.py` render Devanagari serials (Noto Sans
   Devanagari) with realistic faded gray ink, alpha blending, blur and
   JPEG degradation, composited onto real note photos.
5. **Train everything** — `train_verifier_fast.py`, `train_side_lr.py`
   (the shipped front/back model; `train_side.py` is the earlier CNN
   variant), `train_glyph_clean.py` (all small CNNs/LR) and YOLO for
   the digit detector and serial-line detector.
6. **Evaluate** — `scripts/build_synthetic_eval.py` +
   `evaluate_synthetic.py` produce the metrics table above from
   held-out synthetic-composite images.

Key findings are documented in the commit history and scripts —
notably that (a) the dataset has no serial labels, (b) VLM OCR of
real Nepali serial digits is unreliable (contradictory readings), and
(c) synthetic→real transfer for the serial *font* is the main
remaining gap.

## Improving the models

The single highest-value improvement: **a few hundred real front-side
scans with human-verified serial numbers**. Even 200 labeled serial
crops would allow fine-tuning `digit_det.pt` on real ink and likely
lift the symbol accuracy dramatically. Everything else (pipeline,
infra, fallbacks, evaluation harness) is already in place.

Secondary improvements:

- more rotation coverage in digit-detector training (currently ±6°);
- extend side labels (currently ~100 verified images);
- the verifier would benefit from more foreign-banknote negatives.

## Limitations

- Trained on Rs 10 / 100 / 1000 imagery; other denominations should
  still verify as Nepali, but the serial reader may be less reliable.
- Symbol reading is weakest on: heavy blur, glare, extreme rotation
  (> ~25°), and very low resolution serials (< 15 px digit height).
- Prefix letters are detected as a class but not transcribed
  (only the 6 digits are output).
- ~5–7 s per image on a 2-core CPU (tiled scanning).

## Repository layout

- [`nbsx/`](nbsx/) — the inference package (pipeline, CLI, models glue)
- [`scripts/`](scripts/) — data collection, labeling, training, evaluation
- [`tests/`](tests/) — offline test suite (`python -m pytest tests/ -v`)
- [`examples/`](examples/) — usage examples
- [`models/`](models/) — model weights + manifest
- [`src/nepali_banknote_scanner/`](src/nepali_banknote_scanner/) — an earlier
  tesseract-OCR prototype kept for reference (see
  [`docs/legacy-scanner.md`](docs/legacy-scanner.md))

## License

Apache-2.0 — see [LICENSE](LICENSE).

## Credits

- Dataset: [34data/nepali-currency-dataset](https://huggingface.co/datasets/34data/nepali-currency-dataset) (8,000 images)
- Detection: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Devanagari rendering: [Noto Sans Devanagari](https://fonts.google.com/noto/specimen/Noto+Sans+Devanagari) (SIL OFL)

*Nepali banknote imagery belongs to Nepal Rastra Bank; this project is
for research/educational use.*
