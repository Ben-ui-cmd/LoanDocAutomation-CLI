from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from sigform.errors import NoSignatureDetectedError
from sigform.region_config import SignatureRegion
from sigform.signature import extract_signature, locate_signature_roi, make_transparent
from tests.fixtures.synthetic_form import DEFAULT_SIGNATURE_REGION, build_synthetic_scan


def _region_for(scan, padding_ratio: float = 0.15) -> SignatureRegion:
    x, y, w, h = scan.region
    return SignatureRegion(
        x=x,
        y=y,
        w=w,
        h=h,
        canonical_width=scan.width,
        canonical_height=scan.height,
        padding_ratio=padding_ratio,
    )


# ---------------------------------------------------------------------------
# locate_signature_roi
# ---------------------------------------------------------------------------


def test_locate_signature_roi_scales_with_image_size():
    small = np.zeros((200, 300, 3), dtype=np.uint8)
    big = np.zeros((800, 1200, 3), dtype=np.uint8)  # exactly 4x in each dimension
    region = SignatureRegion(x=0.5, y=0.6, w=0.2, h=0.1, canonical_width=300, canonical_height=200, padding_ratio=0.0)

    small_box = locate_signature_roi(small, region)
    big_box = locate_signature_roi(big, region)

    assert big_box == tuple(v * 4 for v in small_box)


def test_locate_signature_roi_applies_padding_ratio():
    image = np.zeros((1000, 1000, 3), dtype=np.uint8)
    no_padding = SignatureRegion(x=0.4, y=0.4, w=0.2, h=0.2, canonical_width=1000, canonical_height=1000, padding_ratio=0.0)
    with_padding = SignatureRegion(x=0.4, y=0.4, w=0.2, h=0.2, canonical_width=1000, canonical_height=1000, padding_ratio=0.5)

    box_no_pad = locate_signature_roi(image, no_padding)
    box_padded = locate_signature_roi(image, with_padding)

    x1, y1, x2, y2 = box_no_pad
    px1, py1, px2, py2 = box_padded
    assert px1 < x1
    assert py1 < y1
    assert px2 > x2
    assert py2 > y2


def test_locate_signature_roi_clips_to_image_bounds():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    # A region near the edge with heavy padding should clip, not go negative
    # or past the frame.
    region = SignatureRegion(x=0.9, y=0.9, w=0.09, h=0.09, canonical_width=100, canonical_height=100, padding_ratio=5.0)

    x1, y1, x2, y2 = locate_signature_roi(image, region)

    assert x1 >= 0
    assert y1 >= 0
    assert x2 <= 100
    assert y2 <= 100


def test_locate_signature_roi_returns_integers():
    image = np.zeros((417, 613, 3), dtype=np.uint8)
    region = SignatureRegion(x=0.33, y=0.33, w=0.2, h=0.15, canonical_width=613, canonical_height=417)
    box = locate_signature_roi(image, region)
    assert all(isinstance(v, int) for v in box)


# ---------------------------------------------------------------------------
# extract_signature
# ---------------------------------------------------------------------------


def test_extract_signature_tightens_around_known_scribble():
    scan = build_synthetic_scan(draw_border=False)
    region = _region_for(scan)
    roi = locate_signature_roi(scan.image, region)

    color_crop, ink_mask = extract_signature(scan.image, roi)

    gt_x1, gt_y1, gt_x2, gt_y2 = scan.ink_bbox_px
    gt_width, gt_height = gt_x2 - gt_x1, gt_y2 - gt_y1

    # The crop should be tightened to roughly the ink's own size (plus the
    # small fixed pixel padding), not the whole (much larger) coarse ROI.
    roi_width, roi_height = roi[2] - roi[0], roi[3] - roi[1]
    assert color_crop.shape[1] < roi_width
    assert color_crop.shape[0] < roi_height
    assert abs(color_crop.shape[1] - gt_width) <= 30
    assert abs(color_crop.shape[0] - gt_height) <= 30
    assert color_crop.shape[:2] == ink_mask.shape[:2]


def test_extract_signature_immune_to_small_noise_specks():
    clean_scan = build_synthetic_scan(draw_border=False, noise_dot_count=0)
    noisy_scan = build_synthetic_scan(draw_border=False, noise_dot_count=25)
    region = _region_for(clean_scan)

    clean_roi = locate_signature_roi(clean_scan.image, region)
    noisy_roi = locate_signature_roi(noisy_scan.image, region)

    clean_crop, _ = extract_signature(clean_scan.image, clean_roi)
    noisy_crop, _ = extract_signature(noisy_scan.image, noisy_roi)

    # Noise dots are scattered clear of the real ink and are individually
    # below the minimum contour area, so they should not change the
    # computed bounding box at all.
    assert clean_crop.shape == noisy_crop.shape


def test_extract_signature_area_filter_drops_speck_but_keeps_scribble():
    from sigform.signature import MIN_INK_CONTOUR_AREA, _clean_ink_mask

    scan = build_synthetic_scan(draw_border=False, noise_dot_count=30)
    region = _region_for(scan)
    roi = locate_signature_roi(scan.image, region)
    x1, y1, x2, y2 = roi
    crop = scan.image[y1:y2, x1:x2]

    import cv2

    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    cleaned = _clean_ink_mask(gray_crop)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours]

    assert any(area >= MIN_INK_CONTOUR_AREA for area in areas), "the scribble itself must survive"
    # There should be at least one contour (a stray dot) small enough that
    # the area filter is actually doing something, not merely a no-op.
    assert any(0 < area < MIN_INK_CONTOUR_AREA for area in areas)


def test_extract_signature_raises_on_blank_roi():
    blank = np.full((300, 300, 3), 255, dtype=np.uint8)
    with pytest.raises(NoSignatureDetectedError):
        extract_signature(blank, (50, 50, 250, 250))


def test_extract_signature_raises_on_zero_size_crop():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    with pytest.raises(NoSignatureDetectedError):
        extract_signature(image, (50, 50, 50, 80))  # zero width


def test_extract_signature_custom_min_ink_area_and_padding():
    scan = build_synthetic_scan(draw_border=False)
    region = _region_for(scan)
    roi = locate_signature_roi(scan.image, region)

    tight_crop, _ = extract_signature(scan.image, roi, ink_padding_px=2)
    padded_crop, _ = extract_signature(scan.image, roi, ink_padding_px=40)

    assert padded_crop.shape[0] > tight_crop.shape[0]
    assert padded_crop.shape[1] > tight_crop.shape[1]


# ---------------------------------------------------------------------------
# make_transparent
# ---------------------------------------------------------------------------


def test_make_transparent_alpha_matches_ink_mask():
    color_crop = np.full((40, 40, 3), 200, dtype=np.uint8)
    ink_mask = np.zeros((40, 40), dtype=np.uint8)
    ink_mask[10:20, 10:20] = 255  # a small "ink" square in the middle

    rgba = make_transparent(color_crop, ink_mask)
    array = np.array(rgba)

    assert array.shape == (40, 40, 4)
    background_alpha = array[0:5, 0:5, 3]
    ink_alpha = array[10:20, 10:20, 3]
    assert np.all(background_alpha == 0)
    assert np.all(ink_alpha == 255)


def test_make_transparent_returns_rgba_image():
    color_crop = np.zeros((10, 10, 3), dtype=np.uint8)
    ink_mask = np.zeros((10, 10), dtype=np.uint8)
    rgba = make_transparent(color_crop, ink_mask)
    assert isinstance(rgba, Image.Image)
    assert rgba.mode == "RGBA"


def test_make_transparent_handles_grayscale_color_crop():
    color_crop = np.full((10, 10), 128, dtype=np.uint8)
    ink_mask = np.full((10, 10), 255, dtype=np.uint8)
    rgba = make_transparent(color_crop, ink_mask)
    array = np.array(rgba)
    assert array.shape == (10, 10, 4)
    assert np.all(array[:, :, 3] == 255)
