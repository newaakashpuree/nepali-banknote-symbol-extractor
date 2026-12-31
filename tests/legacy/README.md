# Legacy prototype tests

These tests belong to the earlier `nepali_banknote_scanner` tesseract-OCR
prototype (see [`src/nepali_banknote_scanner/`](../../src/nepali_banknote_scanner/)
and [`docs/legacy-scanner.md`](../../docs/legacy-scanner.md)). They are
excluded from the default test run (`python -m pytest tests/`) because
they require the legacy package to be installed:

```bash
pip install -e .
python -m pytest tests/legacy -v
```

Note: the legacy `pyproject.toml` pins `requires-python >=3.13,<3.14`.
