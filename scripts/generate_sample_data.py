"""Regenerate sample_data/scans/ -- a handful of synthetic "scanned form"
images, ready to run ``python -m sigform process`` on immediately.

There is no real scanned form or real applicant data anywhere in this
project. Every image this script produces is generated procedurally by
``tests/fixtures/synthetic_form.py`` (the same generator the test suite
uses), not photographed or hand-drawn, and none of it represents a real
person. It exists purely so a clone of this repo has something to run the
CLI against right away.

Usage (from the repo root):

    python scripts/generate_sample_data.py

This script is a development convenience, not part of the installed
``sigform`` package -- it deliberately reuses the *test* fixture module so
the checked-in samples stay reproducible from the same code the test suite
is graded against, the same way ``sigform build-template`` keeps the
checked-in docx template reproducible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tests.fixtures.synthetic_form import (  # noqa: E402
    apply_scan_artifacts,
    build_rotated_photo,
    build_synthetic_scan,
)

OUTPUT_DIR = REPO_ROOT / "sample_data" / "scans"

# Production-scale canonical size, matching config/loan_form_region.json's
# canonical_width/canonical_height, halved for reasonable file sizes while
# keeping the exact same aspect ratio.
# Kept small deliberately: at this canvas size, the default region config's
# signature ROI (after its padding ratio) sits close enough to the page
# edge that a wide border would overlap it and always register as "ink",
# masking whether the actual signature area was blank. A ~3.6% margin
# clears the ROI while still surviving the sample set's mild rotations.
WIDTH = 1240
HEIGHT = 1754
BORDER_MARGIN = 45


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. A clean, straight scan -- the easy case.
    clean = build_synthetic_scan(width=WIDTH, height=HEIGHT, border_margin=BORDER_MARGIN, seed=1)
    cv2.imwrite(str(OUTPUT_DIR / "scan_01_clean.png"), clean.image)

    # 2. A mild rotation plus a touch of blur, saved as a JPEG.
    scan_2 = build_synthetic_scan(width=WIDTH, height=HEIGHT, border_margin=BORDER_MARGIN, seed=2)
    degraded_2 = apply_scan_artifacts(scan_2.image, rotation_deg=3.5, blur_ksize=3)
    cv2.imwrite(str(OUTPUT_DIR / "scan_02_rotated.jpg"), degraded_2, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 3. Sensor noise and heavier JPEG recompression.
    scan_3 = build_synthetic_scan(width=WIDTH, height=HEIGHT, border_margin=BORDER_MARGIN, seed=3)
    degraded_3 = apply_scan_artifacts(scan_3.image, noise_sigma=6.0, jpeg_quality=70)
    cv2.imwrite(str(OUTPUT_DIR / "scan_03_noisy.jpg"), degraded_3, [cv2.IMWRITE_JPEG_QUALITY, 70])

    # 4. A page photographed at an angle against a background, rather than
    # a flatbed scan -- exercises the perspective/rotation quad-detection
    # path end to end.
    scan_4 = build_synthetic_scan(width=WIDTH, height=HEIGHT, border_margin=BORDER_MARGIN, seed=4)
    photo_4 = build_rotated_photo(scan_4, angle_deg=-6.0)
    cv2.imwrite(str(OUTPUT_DIR / "scan_04_angled_photo.jpg"), photo_4, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 5. A form with nothing signed yet -- demonstrates the honest
    # "SKIPPED (no signature detected)" outcome rather than pretending
    # every input always succeeds.
    scan_5 = build_synthetic_scan(width=WIDTH, height=HEIGHT, border_margin=BORDER_MARGIN, seed=5)
    x, y, w, h = scan_5.region
    x1, y1 = int(x * scan_5.width), int(y * scan_5.height)
    x2, y2 = int((x + w) * scan_5.width), int((y + h) * scan_5.height)
    scan_5.image[y1:y2, x1:x2] = 255
    cv2.imwrite(str(OUTPUT_DIR / "scan_05_unsigned.png"), scan_5.image)

    print(f"Wrote 5 synthetic sample scans to '{OUTPUT_DIR}'.")


if __name__ == "__main__":
    main()
