from __future__ import annotations

import logging

import cv2
import numpy as np

from sigform.errors import FormDetectionError

logger = logging.getLogger(__name__)

DEFAULT_CANONICAL_WIDTH = 2480
DEFAULT_CANONICAL_HEIGHT = 3508

# A detected 4-point contour is only trusted as "the page" if it covers at
# least this fraction of the frame -- otherwise it's more likely a printed
# box or table on the form, not the outer page border.
MIN_QUAD_AREA_FRACTION = 0.4

CANNY_LOW = 50
CANNY_HIGH = 150

_HOUGH_THRESHOLD = 100
_HOUGH_MAX_LINE_GAP = 20
_MIN_ROTATION_DEG = 0.05  # below this, treat as "already straight"


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 arbitrary points as top-left, top-right, bottom-right,
    bottom-left using the classic sum/difference trick: top-left has the
    smallest x+y, bottom-right the largest x+y, top-right the largest
    x-y, bottom-left the smallest x-y.
    """
    pts = pts.reshape(4, 2).astype(np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)

    total = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(total)]
    ordered[2] = pts[np.argmax(total)]

    diff = pts[:, 0] - pts[:, 1]
    ordered[1] = pts[np.argmax(diff)]
    ordered[3] = pts[np.argmin(diff)]

    return ordered


def _find_largest_quad(edge_image: np.ndarray, image_area: float) -> np.ndarray | None:
    """Find the largest external contour and, if it both covers a large
    fraction of the frame and approximates to exactly 4 points, return
    those points. Otherwise return None so the caller can fall back."""
    contours, _ = cv2.findContours(edge_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < image_area * MIN_QUAD_AREA_FRACTION:
        return None

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

    if len(approx) != 4:
        return None

    return approx


def _hough_rotation_angle(edge_image: np.ndarray) -> float | None:
    """Estimate the page's rotation from the median angle of near-horizontal
    Hough line segments. Using the median (rather than the mean) makes the
    estimate robust to a handful of unrelated diagonal edges (handwriting,
    noise) that don't reflect the true page skew."""
    height, width = edge_image.shape[:2]
    lines = cv2.HoughLinesP(
        edge_image,
        1,
        np.pi / 180,
        threshold=_HOUGH_THRESHOLD,
        minLineLength=max(width, height) // 4,
        maxLineGap=_HOUGH_MAX_LINE_GAP,
    )
    if lines is None:
        return None

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        # Keep only near-horizontal lines (page top/bottom edges, ruled
        # lines) -- near-vertical lines would bias the estimate.
        if abs(angle) <= 45:
            angles.append(angle)

    if not angles:
        return None

    return float(np.median(angles))


def deskew_form(
    image: np.ndarray,
    canonical_width: int = DEFAULT_CANONICAL_WIDTH,
    canonical_height: int = DEFAULT_CANONICAL_HEIGHT,
) -> np.ndarray:
    """Normalize a photographed/scanned form to a fixed canonical size and
    orientation, in order of preference:

    1. Detect the page's 4-corner quadrilateral (grayscale -> blur -> Canny
       -> dilate -> largest external contour -> approxPolyDP) and, if it's
       confidently a 4-point quad covering most of the frame,
       perspective-warp it to the canonical size.
    2. Otherwise, estimate a rotation angle from the median angle of
       near-horizontal Hough line segments and rotate to correct it.
    3. Otherwise, log a warning and resize the original as-is. This
       function never raises for a merely hard-to-deskew image -- a
       single bad scan must not abort a whole batch.
    """
    if image is None or image.size == 0:
        raise FormDetectionError("Cannot deskew an empty image.")

    height, width = image.shape[:2]
    image_area = float(width * height)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    dilated = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)

    quad = _find_largest_quad(dilated, image_area)
    if quad is not None:
        ordered = _order_quad_points(quad)
        destination = np.array(
            [
                [0, 0],
                [canonical_width - 1, 0],
                [canonical_width - 1, canonical_height - 1],
                [0, canonical_height - 1],
            ],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(ordered, destination)
        warped = cv2.warpPerspective(image, matrix, (canonical_width, canonical_height))
        logger.debug("deskew_form: page quad detected, used perspective warp")
        return warped

    angle = _hough_rotation_angle(dilated)
    if angle is not None and abs(angle) > _MIN_ROTATION_DEG:
        center = (width / 2.0, height / 2.0)
        # cv2.getRotationMatrix2D(center, theta, 1.0) shifts every line's
        # arctan2-measured angle by -theta (verified empirically: rotating
        # a horizontal line by theta=+6 degrees makes it measure as
        # approximately -6 degrees). So to drive the measured angle to
        # zero we rotate by exactly the measured angle itself, not its
        # negation -- using -angle here would double the skew instead of
        # correcting it.
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            image, rotation_matrix, (width, height), borderMode=cv2.BORDER_REPLICATE
        )
        resized = cv2.resize(rotated, (canonical_width, canonical_height))
        logger.debug("deskew_form: no confident quad, used Hough rotation (angle=%.3f deg)", angle)
        return resized

    logger.warning(
        "deskew_form: could not confidently detect a page border or rotation; "
        "resizing without deskewing"
    )
    return cv2.resize(image, (canonical_width, canonical_height))
