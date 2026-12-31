"""NBSX — Nepali Banknote Symbol eXtractor.

Offline pipeline that verifies an image is a Nepali banknote, checks the
side (asking you to turn the note around when the back is scanned), and
extracts the 6-digit Devanagari serial number, returning it in English
numerals.
"""
from .pipeline import Pipeline, Result  # noqa: F401

__version__ = "1.0.0"
__all__ = ["Pipeline", "Result"]
