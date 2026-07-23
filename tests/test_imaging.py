from __future__ import annotations

import cv2
import numpy as np
import pytest

from sigform.errors import FormDetectionError
from sigform.imaging import (
    CANNY_HIGH,
    CANNY_LOW,
    _find_largest_quad,
    _hough_rotation_angle,
    _order_quad_points,
    deskew_form,
)
from tests.fixtures.synthetic_form import (
    build_perspective_photo,
    build_rotated_photo,
    build_synthetic_scan,
)


def _edges(image: np.ndarray) -> np.ndarray:
    """Reproduce deskew_form's own preprocessing so tests can call the
    private detection helpers directly for white-box assertions."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    return cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)


def _blurred_gray(image: np.ndarray, ksize: int = 15) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized cross-correlation between two same-size images, computed
    on a heavily blurred grayscale copy of each so a few pixels of residual
    misalignment (interpolation, antialiasing) don't dominate the score --
    only genuine geometric mismatch should tank it."""
    return float(cv2.matchTemplate(_blurred_gray(a), _blurred_gray(b), cv2.TM_CCOEFF_NORMED)[0, 0])


# ---------------------------------------------------------------------------
# deskew_form: quad-detection path recovering a known pure rotation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [-12.0, -6.0, 4.0, 9.0])
def test_deskew_form_recovers_known_rotation_via_quad_path(angle):
    scan = build_synthetic_scan()
    photo = build_rotated_photo(scan, angle)

    deskewed = deskew_form(photo, scan.width, scan.height)

    recovered_correlation = _correlation(deskewed, scan.image)
    baseline_correlation = _correlation(photo, scan.image)

    assert deskewed.shape[:2] == (scan.height, scan.width)
    assert recovered_correlation > 0.75
    assert recovered_correlation > baseline_correlation + 0.5


def test_deskew_form_rotation_recovery_uses_quad_path(caplog):
    import logging

    scan = build_synthetic_scan()
    photo = build_rotated_photo(scan, 7.0)

    with caplog.at_level(logging.DEBUG, logger="sigform.imaging"):
        deskew_form(photo, scan.width, scan.height)

    assert any("perspective warp" in record.message for record in caplog.records)


# ---------------------------------------------------------------------------
# deskew_form: quad-detection path recovering a known PERSPECTIVE warp
# ---------------------------------------------------------------------------


def test_deskew_form_recovers_known_perspective_warp():
    scan = build_synthetic_scan()
    photo = build_perspective_photo(scan)

    deskewed = deskew_form(photo, scan.width, scan.height)

    recovered_correlation = _correlation(deskewed, scan.image)
    baseline_correlation = _correlation(photo, scan.image)

    assert recovered_correlation > 0.75
    assert recovered_correlation > baseline_correlation + 0.5


def test_deskew_form_perspective_quad_covers_large_area_fraction():
    scan = build_synthetic_scan()
    photo = build_perspective_photo(scan)

    quad = _find_largest_quad(_edges(photo), float(scan.width * scan.height))

    assert quad is not None
    assert len(quad) == 4


# ---------------------------------------------------------------------------
# Hough fallback: fires when there's no closed border to find a quad from
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [-9.0, -4.0, 5.0, 8.0])
def test_hough_fallback_fires_and_corrects_rotation_without_a_border(angle):
    from tests.fixtures.synthetic_form import apply_scan_artifacts

    scan = build_synthetic_scan(draw_border=False, draw_ruled_lines=True)
    rotated = apply_scan_artifacts(scan.image, rotation_deg=angle)

    # White-box: confirm the quad path genuinely has nothing to find here,
    # so any rotation correction below can only have come from Hough.
    quad = _find_largest_quad(_edges(rotated), float(scan.width * scan.height))
    assert quad is None

    angle_before = _hough_rotation_angle(_edges(rotated))
    assert angle_before is not None

    deskewed = deskew_form(rotated, scan.width, scan.height)
    angle_after = _hough_rotation_angle(_edges(deskewed))

    assert angle_after is not None
    assert abs(angle_after) < abs(angle_before) / 2


def test_hough_fallback_logs_when_used(caplog):
    import logging

    from tests.fixtures.synthetic_form import apply_scan_artifacts

    scan = build_synthetic_scan(draw_border=False, draw_ruled_lines=True)
    rotated = apply_scan_artifacts(scan.image, rotation_deg=6.0)

    with caplog.at_level(logging.DEBUG, logger="sigform.imaging"):
        deskew_form(rotated, scan.width, scan.height)

    assert any("Hough rotation" in record.message for record in caplog.records)


# ---------------------------------------------------------------------------
# Give-up path: neither a confident quad nor a confident rotation
# ---------------------------------------------------------------------------


def test_deskew_form_gives_up_gracefully_on_blank_image(caplog):
    import logging

    blank = np.full((400, 300, 3), 255, dtype=np.uint8)

    with caplog.at_level(logging.WARNING, logger="sigform.imaging"):
        result = deskew_form(blank, 200, 150)

    assert result.shape[:2] == (150, 200)
    assert any("could not confidently detect" in record.message for record in caplog.records)


def test_deskew_form_never_raises_for_a_hard_to_deskew_image():
    noise = np.random.default_rng(0).integers(0, 255, size=(300, 200, 3), dtype=np.uint8)
    result = deskew_form(noise, 150, 100)
    assert result.shape[:2] == (100, 150)


def test_deskew_form_raises_form_detection_error_on_empty_image():
    with pytest.raises(FormDetectionError):
        deskew_form(np.zeros((0, 0, 3), dtype=np.uint8), 100, 100)


def test_deskew_form_accepts_grayscale_input():
    scan = build_synthetic_scan()
    gray = cv2.cvtColor(scan.image, cv2.COLOR_BGR2GRAY)
    result = deskew_form(gray, scan.width, scan.height)
    assert result.shape[0] == scan.height
    assert result.shape[1] == scan.width


def test_deskew_form_resizes_to_requested_canonical_size():
    scan = build_synthetic_scan()
    result = deskew_form(scan.image, 400, 500)
    assert result.shape[:2] == (500, 400)


# ---------------------------------------------------------------------------
# _order_quad_points
# ---------------------------------------------------------------------------


def test_order_quad_points_orders_scrambled_points_as_tl_tr_br_bl():
    # Deliberately scrambled input order.
    pts = np.array([[100, 100], [0, 0], [100, 0], [0, 100]], dtype=np.float32)
    ordered = _order_quad_points(pts)

    top_left, top_right, bottom_right, bottom_left = ordered
    assert tuple(top_left) == (0.0, 0.0)
    assert tuple(top_right) == (100.0, 0.0)
    assert tuple(bottom_right) == (100.0, 100.0)
    assert tuple(bottom_left) == (0.0, 100.0)


# ---------------------------------------------------------------------------
# _find_largest_quad / _hough_rotation_angle direct edge cases
# ---------------------------------------------------------------------------


def test_find_largest_quad_returns_none_for_blank_edges():
    blank_edges = np.zeros((300, 200), dtype=np.uint8)
    assert _find_largest_quad(blank_edges, 300 * 200) is None


def test_find_largest_quad_rejects_small_quad_below_area_threshold():
    edges = np.zeros((400, 400), dtype=np.uint8)
    cv2.rectangle(edges, (10, 10), (60, 60), 255, 2)  # tiny, well under 40% of frame
    assert _find_largest_quad(edges, 400 * 400) is None


def test_hough_rotation_angle_returns_none_when_no_lines_present():
    blank_edges = np.zeros((300, 200), dtype=np.uint8)
    assert _hough_rotation_angle(blank_edges) is None
