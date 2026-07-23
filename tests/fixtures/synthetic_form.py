"""Synthetic scanned-form generator used only by the test suite.

There is no real scanned form or real applicant data anywhere in this
project. Every "scan" used in tests (and every sample under
``sample_data/scans/``) is generated here, procedurally, with numpy/OpenCV:
a plain white canvas, a printed border, a few placeholder printed field
labels drawn with OpenCV's built-in Hershey font, and a jittered polyline
standing in for a handwritten signature at a location this module always
knows exactly (so tests can assert against ground truth instead of eyeballing
results).

``apply_scan_artifacts`` then optionally reproduces the kind of degradation
a real photographed/scanned page would have -- rotation, blur, sensor noise,
JPEG recompression -- each with a *known* ground-truth parameter, so tests
can assert the pipeline recovers from a *specific, quantified* amount of
damage rather than merely "an image that looks noisy".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_WIDTH = 620
DEFAULT_HEIGHT = 877
# Generous enough that the printed border rectangle stays fully inside the
# frame (and therefore stays a single closed contour) even after an
# in-place rotation of several degrees around the canvas center -- a
# tighter margin gets the border corners clipped off-frame by the
# rotation, which breaks the closed contour the quad-detection path needs.
DEFAULT_BORDER_MARGIN = 80
DEFAULT_BORDER_THICKNESS = 3

# Matches config/loan_form_region.json so fixtures line up with the shipped
# default region config out of the box.
DEFAULT_SIGNATURE_REGION = (0.55, 0.82, 0.35, 0.1)


@dataclass
class SyntheticScan:
    """A generated form image plus the ground truth needed to grade
    extraction results against it."""

    image: np.ndarray
    width: int
    height: int
    region: tuple[float, float, float, float]
    # Ground-truth ink bounding box (x1, y1, x2, y2) of the scribble itself,
    # in the same pixel coordinate space as ``image`` -- excludes any noise
    # dots, which are deliberately kept clear of this box.
    ink_bbox_px: tuple[int, int, int, int]


def _draw_printed_fields(canvas: np.ndarray, width: int, height: int) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    labels = [
        "Applicant Name: ______________",
        "Loan Amount Requested: _______",
        "Loan Purpose: ________________",
    ]
    start_y = int(height * 0.15)
    line_gap = int(height * 0.07)
    for index, label in enumerate(labels):
        y = start_y + index * line_gap
        cv2.putText(
            canvas, label, (int(width * 0.08), y), font, 0.55, (0, 0, 0), 1, cv2.LINE_AA
        )


def _draw_scribble(
    canvas: np.ndarray,
    box_px: tuple[int, int, int, int],
    rng: np.random.Generator,
    thickness: int = 2,
) -> tuple[int, int, int, int]:
    """Draw a jittered polyline "signature" inset within ``box_px`` and
    return its actual ink bounding box in ``canvas`` pixel coordinates
    (a small allowance for line thickness included, noise dots excluded).
    """
    x1, y1, x2, y2 = box_px
    inset_x = int((x2 - x1) * 0.15)
    inset_y = int((y2 - y1) * 0.22)
    ix1, iy1, ix2, iy2 = x1 + inset_x, y1 + inset_y, x2 - inset_x, y2 - inset_y

    n_points = 16
    xs = np.linspace(ix1, ix2, n_points)
    mid_y = (iy1 + iy2) / 2.0
    amplitude = max((iy2 - iy1) / 2.0, 3.0)
    ys = mid_y + amplitude * np.sin(np.linspace(0, 3 * np.pi, n_points))
    jitter = rng.uniform(-amplitude * 0.2, amplitude * 0.2, size=n_points)
    ys = np.clip(ys + jitter, iy1, iy2)

    points = np.stack([xs, ys], axis=1).astype(np.int32)
    cv2.polylines(
        canvas, [points], isClosed=False, color=(20, 20, 20), thickness=thickness, lineType=cv2.LINE_AA
    )

    pad = thickness
    bbox = (
        int(points[:, 0].min()) - pad,
        int(points[:, 1].min()) - pad,
        int(points[:, 0].max()) + pad,
        int(points[:, 1].max()) + pad,
    )
    return bbox


def build_synthetic_scan(
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    *,
    border_margin: int = DEFAULT_BORDER_MARGIN,
    draw_border: bool = True,
    draw_ruled_lines: bool = False,
    signature_region: tuple[float, float, float, float] = DEFAULT_SIGNATURE_REGION,
    noise_dot_count: int = 0,
    seed: int | None = 0,
) -> SyntheticScan:
    """Build one synthetic "scanned form" from scratch.

    ``draw_border`` draws a printed rectangular page border (used to test
    the quad/perspective deskew path). ``draw_ruled_lines`` instead draws a
    few long horizontal ruled lines with no closed border at all -- used to
    force the Hough-rotation fallback path, since there is then no large
    closed quadrilateral contour for ``imaging._find_largest_quad`` to find.
    ``noise_dot_count`` scatters small stray ink specks inside the
    signature region, clear of the actual scribble, to test that
    :func:`sigform.signature.extract_signature`'s area filter ignores them.
    """
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    rng = np.random.default_rng(seed)

    if draw_border:
        cv2.rectangle(
            canvas,
            (border_margin, border_margin),
            (width - border_margin, height - border_margin),
            (0, 0, 0),
            DEFAULT_BORDER_THICKNESS,
        )

    if draw_ruled_lines:
        for frac_y in (0.25, 0.40, 0.55):
            y = int(height * frac_y)
            cv2.line(
                canvas, (int(width * 0.08), y), (int(width * 0.92), y), (0, 0, 0), 2, cv2.LINE_AA
            )

    _draw_printed_fields(canvas, width, height)

    rx, ry, rw, rh = signature_region
    box_px = (
        int(rx * width),
        int(ry * height),
        int((rx + rw) * width),
        int((ry + rh) * height),
    )
    ink_bbox = _draw_scribble(canvas, box_px, rng)

    if noise_dot_count > 0:
        # Radius chosen so each speck survives extract_signature's 3x3
        # morphological opening as its own small contour (a 1px dot simply
        # gets erased by that step, never reaching the area filter at all)
        # while still landing comfortably under MIN_INK_CONTOUR_AREA, so
        # the area filter itself -- not the morphology step -- is what's
        # under test.
        noise_dot_radius = 3
        min_dot_spacing = 14  # keep dots from merging into one larger blob
        placed_centers: list[tuple[int, int]] = []
        attempts = 0
        placed = 0
        while placed < noise_dot_count and attempts < noise_dot_count * 40:
            attempts += 1
            x = int(rng.integers(box_px[0] + noise_dot_radius, box_px[2] - noise_dot_radius))
            y = int(rng.integers(box_px[1] + noise_dot_radius, box_px[3] - noise_dot_radius))
            # Keep stray dots clear of the real ink so they exercise the
            # area filter instead of merging into the scribble's contour.
            clear_of_ink = (
                x < ink_bbox[0] - 8
                or x > ink_bbox[2] + 8
                or y < ink_bbox[1] - 8
                or y > ink_bbox[3] + 8
            )
            if not clear_of_ink:
                continue
            # Keep clear of previously placed dots too, so morphological
            # closing can't merge several specks into one larger blob that
            # would slip past the area filter.
            too_close_to_other_dot = any(
                (x - px) ** 2 + (y - py) ** 2 < min_dot_spacing**2 for px, py in placed_centers
            )
            if too_close_to_other_dot:
                continue
            cv2.circle(canvas, (x, y), noise_dot_radius, (30, 30, 30), -1)
            placed_centers.append((x, y))
            placed += 1

    return SyntheticScan(
        image=canvas, width=width, height=height, region=signature_region, ink_bbox_px=ink_bbox
    )


def apply_scan_artifacts(
    image: np.ndarray,
    *,
    rotation_deg: float = 0.0,
    blur_ksize: int = 0,
    noise_sigma: float = 0.0,
    jpeg_quality: int | None = None,
    seed: int | None = 0,
) -> np.ndarray:
    """Apply zero or more scan/camera artifacts, each with a known ground
    truth: a rotation by an exact angle (``warpAffine``, replicated
    border), a Gaussian blur, additive Gaussian sensor noise (clipped to a
    valid pixel range), and/or JPEG recompression at a given quality."""
    result = image

    if rotation_deg:
        height, width = result.shape[:2]
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, rotation_deg, 1.0)
        result = cv2.warpAffine(
            result, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE
        )

    if blur_ksize and blur_ksize > 1:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        result = cv2.GaussianBlur(result, (k, k), 0)

    if noise_sigma:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, noise_sigma, result.shape)
        result = np.clip(result.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if jpeg_quality is not None:
        ok, buffer = cv2.imencode(".jpg", result, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if decoded is not None:
                result = decoded

    return result


DEFAULT_PERSPECTIVE_DST_FRACTIONS = (
    (0.09, 0.07),
    (0.94, 0.03),
    (0.92, 0.96),
    (0.05, 0.90),
)


def build_perspective_photo(
    scan: SyntheticScan,
    *,
    dst_quad_fractions: tuple[tuple[float, float], ...] = DEFAULT_PERSPECTIVE_DST_FRACTIONS,
    background_value: int = 180,
) -> np.ndarray:
    """Simulate a photo of ``scan`` taken at an angle: perspective-warp its
    full frame onto a known, deliberately non-rectangular quadrilateral
    (``dst_quad_fractions``, as fractions of the frame, in
    top-left/top-right/bottom-right/bottom-left order) within a same-size
    canvas. ``cv2.warpPerspective`` itself fills everything outside that
    quad with ``background_value``, so the result is a page photographed
    against a flat, contrasting background -- the outer edge of the page
    is the largest closed contour in the frame, exactly what
    :func:`sigform.imaging.deskew_form`'s quad-detection path looks for.
    """
    height, width = scan.image.shape[:2]

    src_quad = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    dst_quad = np.array(
        [[fx * width, fy * height] for fx, fy in dst_quad_fractions], dtype=np.float32
    )

    matrix = cv2.getPerspectiveTransform(src_quad, dst_quad)
    photo = cv2.warpPerspective(
        scan.image,
        matrix,
        (width, height),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(background_value, background_value, background_value),
    )
    return photo


def _similarity_quad_fractions(
    angle_deg: float, scale: float, center: tuple[float, float] = (0.5, 0.5)
) -> tuple[tuple[float, float], ...]:
    """Fractional TL/TR/BR/BL corners of the unit square after a pure
    rotate+uniform-scale about ``center`` -- a projective warp with *no*
    real perspective skew, used to build a plain-rotation photo fixture
    through the same background-composite mechanism as
    :func:`build_perspective_photo`."""
    theta = np.radians(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cx, cy = center
    corners = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))

    rotated = []
    for x, y in corners:
        dx, dy = (x - cx) * scale, (y - cy) * scale
        new_dx = dx * cos_t - dy * sin_t
        new_dy = dx * sin_t + dy * cos_t
        rotated.append((cx + new_dx, cy + new_dy))
    return tuple(rotated)


def build_rotated_photo(
    scan: SyntheticScan,
    angle_deg: float,
    *,
    scale: float = 0.82,
    background_value: int = 180,
) -> np.ndarray:
    """Simulate a photo of ``scan`` taken square-on but rotated by exactly
    ``angle_deg`` (no perspective skew) against a flat background, via the
    same mechanism as :func:`build_perspective_photo`. Used to test that
    the quad-detection deskew path recovers a known *pure* rotation, as
    opposed to :func:`build_perspective_photo`'s genuine projective skew.
    """
    dst_fractions = _similarity_quad_fractions(angle_deg, scale)
    return build_perspective_photo(
        scan, dst_quad_fractions=dst_fractions, background_value=background_value
    )
