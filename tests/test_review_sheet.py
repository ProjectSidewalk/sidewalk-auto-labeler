"""The shared review-sheet module (#222): scripts/review_sheet.py, review_sheet.js and the
page template, plus the vendored Project Sidewalk image-adjustment class.

The JS tests run the module's pure functions under node; there is no DOM stub and no
browser harness. Without node they skip locally and fail under CI.
"""
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
VENDOR = REPO / 'scripts/vendor/PanoImageAdjustments.js'
MODULE_JS = REPO / 'scripts/review_sheet.js'
# SidewalkWebpage frontend/js/common/PanoImageAdjustments.js at develop 3d9d1c4, the file as PS has it.
PS_SHA256 = '6c104a3bd29845d720eb301285e69bdf7ca076f8dc05bb1179e2e2fe745b638e'
VENDOR_HEADER_LINES = 2


def test_vendored_adjustments_are_ps_bytes():
    """1. The vendored class is PS's file plus a two-line header, byte for byte."""
    raw = VENDOR.read_bytes()
    body = raw.split(b'\n', VENDOR_HEADER_LINES)[VENDOR_HEADER_LINES]
    got = hashlib.sha256(body).hexdigest()
    assert got == PS_SHA256, (
        f'scripts/vendor/PanoImageAdjustments.js (minus its {VENDOR_HEADER_LINES}-line header) hashes to '
        f'{got}, not PS\'s {PS_SHA256}. Re-vendor by copying SidewalkWebpage '
        'frontend/js/common/PanoImageAdjustments.js unchanged under the header, and check line endings: '
        'the file must be LF (.gitattributes: scripts/vendor/** text eol=lf); a CRLF checkout changes the hash.')
    assert b'\r' not in raw
