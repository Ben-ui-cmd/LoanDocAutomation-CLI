from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

from sigform.errors import NoSignatureDetectedError
from sigform.region_config import SignatureRegion

logger = logging.getLogger(__name__)

Box = tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixel coordinates

# Ink contours with an area below this many pixels are treated as scanner
# noise (stray dots, JPEG speckle) rather than part of the signature.
MIN_INK_CONTOUR_AREA = 40
# Fixed pixel padding added around the detected ink so the crop isn't
# shrink-wrapped exactly to the pen strokes.
INK_PADDING_PX = 12

_ADAPTIVE_BLOCK_SIZE = 25
_ADAPTIVE_C = 10
_MORPH_KERNEL = np.ones((3, 3), np.uint8)


def locate_signature_roi(image: np.ndarray, region: SignatureRegion) -> Box:
    """Convert a normalized :class:`SignatureRegion` into a pixel box on
    ``image``, expanded by the region's padding ratio and clipped to the
    image bounds so a generous config never produces an out-of-range crop.
    """
    height, width = image.shape[:2]

    raw_x = region.x * width
    raw_y = region.y * height
    raw_w = region.w * width
    raw_h = region.h * height

    pad_x = raw_w * region.padding_ratio
    pad_y = raw_h * region.padding_ratio

    x1 = raw_x - pad_x
    y1 = raw_y - pad_y
    x2 = raw_x + raw_w + pad_x
    y2 = raw_y + raw_h + pad_y

    x1 = max(0, int(round(x1)))
    y1 = max(0, int(round(y1)))
    x2 = min(width, int(round(x2)))
    y2 = min(height, int(round(y2)))

    return (x1, y1, x2, y2)


def _clean_ink_mask(gray_crop: np.ndarray) -> np.ndarray:
    denoised = cv2.fastNlMeansDenoising(gray_crop, h=10)
    thresholded = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        _ADAPTIVE_BLOCK_SIZE,
        _ADAPTIVE_C,
    )
    opened = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, _MORPH_KERNEL)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _MORPH_KERNEL)
    return closed


def extract_signature(
    image: np.ndarray,
    roi_box: Box,
    *,
    min_ink_area: int = MIN_INK_CONTOUR_AREA,
    ink_padding_px: int = INK_PADDING_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """Tighten a coarse ROI down to the actual ink.

    Crops ``image`` to ``roi_box``, denoises and adaptive-thresholds it to
    a binary ink mask, drops contours smaller than ``min_ink_area`` (scanner
    noise), and unions the surviving contours' bounding rectangles into one
    box. Raises :class:`NoSignatureDetectedError` if nothing survives the
    filter. Returns ``(color_crop, ink_mask)``, both cropped to the same
    padded ink bounding box -- ``color_crop`` from the original color image
    (for the final embedded picture), ``ink_mask`` as the binary mask (for
    building the alpha channel).
    """
    x1, y1, x2, y2 = roi_box
    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        raise NoSignatureDetectedError("Signature ROI is empty (zero-size crop).")

    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    cleaned = _clean_ink_mask(gray_crop)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    surviving_boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_ink_area]

    if not surviving_boxes:
        raise NoSignatureDetectedError(
            "No ink survived noise filtering inside the signature region -- "
            "the form may be blank or the region config may be misaligned."
        )

    crop_height, crop_width = cleaned.shape[:2]

    ux1 = min(bx for bx, by, bw, bh in surviving_boxes)
    uy1 = min(by for bx, by, bw, bh in surviving_boxes)
    ux2 = max(bx + bw for bx, by, bw, bh in surviving_boxes)
    uy2 = max(by + bh for bx, by, bw, bh in surviving_boxes)

    ux1 = max(0, ux1 - ink_padding_px)
    uy1 = max(0, uy1 - ink_padding_px)
    ux2 = min(crop_width, ux2 + ink_padding_px)
    uy2 = min(crop_height, uy2 + ink_padding_px)

    color_signature = crop[uy1:uy2, ux1:ux2]
    ink_mask_signature = cleaned[uy1:uy2, ux1:ux2]

    return color_signature, ink_mask_signature


def make_transparent(color_crop: np.ndarray, ink_mask: np.ndarray) -> Image.Image:
    """Compose an RGBA PIL image from a color crop and its binary ink mask:
    background pixels (mask value 0) become fully transparent, ink pixels
    (mask value 255) stay fully opaque.
    """
    if color_crop.ndim == 2:
        rgb = cv2.cvtColor(color_crop, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(color_crop, cv2.COLOR_BGR2RGB)

    rgba_image = Image.fromarray(rgb).convert("RGBA")
    alpha_channel = Image.fromarray(ink_mask).convert("L")
    rgba_image.putalpha(alpha_channel)
    return rgba_image
