"""Pytest configuration for the NBSX offline test suite.

`tests/legacy/` holds tests from the earlier tesseract-OCR prototype
(nepali_banknote_scanner). They are kept for reference but excluded
from the default run, because they need the legacy package installed:

    pip install -e .                              # installs src/nepali_banknote_scanner
    python -m pytest tests/legacy -v              # run the legacy tests
"""
collect_ignore = ["legacy"]
