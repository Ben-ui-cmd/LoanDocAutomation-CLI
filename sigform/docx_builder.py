from __future__ import annotations

import logging
from pathlib import Path
from typing import BinaryIO

from docx import Document
from docx.shared import Inches
from docx.text.run import Run

from sigform.errors import TemplateError

logger = logging.getLogger(__name__)

DEFAULT_MARKER = "{{signature}}"
DEFAULT_IMAGE_WIDTH_INCHES = 2.0


def _paragraph_runs_matching(paragraphs, marker: str) -> list[Run]:
    matches = []
    for paragraph in paragraphs:
        for run in paragraph.runs:
            if marker in run.text:
                matches.append(run)
    return matches


def find_placeholder_run(document: Document, marker: str = DEFAULT_MARKER) -> Run:
    """Find the single run across the whole document (body paragraphs and
    every table cell's paragraphs) whose text contains ``marker``.

    Raises :class:`TemplateError` if the marker appears zero times or more
    than once anywhere in the document -- either case makes automatic
    insertion ambiguous or impossible.
    """
    matches = _paragraph_runs_matching(document.paragraphs, marker)

    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                matches.extend(_paragraph_runs_matching(cell.paragraphs, marker))

    if len(matches) == 0:
        raise TemplateError(f"Placeholder '{marker}' was not found anywhere in the template.")
    if len(matches) > 1:
        raise TemplateError(
            f"Placeholder '{marker}' was found {len(matches)} times in the template; "
            "expected exactly one."
        )

    return matches[0]


def insert_signature(
    template_path: str | Path,
    image_bytesio: BinaryIO,
    output_path: str | Path,
    marker: str = DEFAULT_MARKER,
    image_width_inches: float = DEFAULT_IMAGE_WIDTH_INCHES,
) -> Path:
    """Open ``template_path``, replace the placeholder run's text with the
    signature picture, and save the filled-in document to ``output_path``.
    """
    document = Document(str(template_path))
    run = find_placeholder_run(document, marker)
    run.text = run.text.replace(marker, "")
    run.add_picture(image_bytesio, width=Inches(image_width_inches))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(output_path))
    logger.debug("insert_signature: wrote filled template to '%s'", output_path)
    return output_path
