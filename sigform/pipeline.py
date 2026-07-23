from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2

from sigform.docx_builder import insert_signature
from sigform.errors import FormDetectionError, NoSignatureDetectedError, SigFormError
from sigform.imaging import deskew_form
from sigform.region_config import SignatureRegion
from sigform.signature import extract_signature, locate_signature_roi, make_transparent

logger = logging.getLogger(__name__)

STATUS_OK = "ok"
STATUS_SKIPPED = "skipped"
STATUS_FAILED = "failed"


@dataclass
class ProcessResult:
    """The outcome of running one scanned image through the full
    deskew -> locate -> extract -> insert pipeline."""

    input_path: Path
    output_path: Path | None
    status: str
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.status == STATUS_OK


def process_one(
    image_path: str | Path,
    template_path: str | Path,
    region: SignatureRegion,
    output_path: str | Path,
    *,
    keep_intermediate_crops: bool = False,
) -> ProcessResult:
    """Run one scanned form all the way through to a filled-in docx.

    Every :class:`SigFormError` subclass raised anywhere along the way
    (unreadable image, no confident signature, missing/duplicate
    placeholder, ...) is caught here and turned into a failed/skipped
    :class:`ProcessResult` instead of propagating, so :mod:`batch` can
    keep processing the rest of a folder past one bad file.

    If ``keep_intermediate_crops`` is set, the color signature crop and its
    binary ink mask are also saved as PNGs next to ``output_path``, named
    after its stem -- handy for calibrating a region config visually.
    """
    image_path = Path(image_path)

    try:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FormDetectionError(
                f"Could not read image file '{image_path}' "
                "(unsupported format, corrupt file, or path does not exist)."
            )

        deskewed = deskew_form(image, region.canonical_width, region.canonical_height)
        roi_box = locate_signature_roi(deskewed, region)

        try:
            color_crop, ink_mask = extract_signature(deskewed, roi_box)
        except NoSignatureDetectedError as err:
            logger.info("process_one: no signature detected in '%s': %s", image_path, err)
            return ProcessResult(
                input_path=image_path, output_path=None, status=STATUS_SKIPPED, error=str(err)
            )

        if keep_intermediate_crops:
            output_path_obj = Path(output_path)
            output_path_obj.parent.mkdir(parents=True, exist_ok=True)
            crop_path = output_path_obj.with_name(f"{output_path_obj.stem}_signature_crop.png")
            mask_path = output_path_obj.with_name(f"{output_path_obj.stem}_signature_mask.png")
            cv2.imwrite(str(crop_path), color_crop)
            cv2.imwrite(str(mask_path), ink_mask)

        rgba_image = make_transparent(color_crop, ink_mask)
        buffer = io.BytesIO()
        rgba_image.save(buffer, format="PNG")
        buffer.seek(0)

        insert_signature(template_path, buffer, output_path)
        return ProcessResult(
            input_path=image_path, output_path=Path(output_path), status=STATUS_OK
        )

    except SigFormError as err:
        logger.warning("process_one: failed processing '%s': %s", image_path, err)
        return ProcessResult(
            input_path=image_path, output_path=None, status=STATUS_FAILED, error=str(err)
        )
    except Exception as err:  # pragma: no cover - defensive safety net
        logger.exception("process_one: unexpected error processing '%s'", image_path)
        return ProcessResult(
            input_path=image_path,
            output_path=None,
            status=STATUS_FAILED,
            error=f"Unexpected error: {err}",
        )
