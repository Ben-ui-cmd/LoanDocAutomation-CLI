from __future__ import annotations

import io
import zipfile

import pytest
from docx import Document
from PIL import Image

from sigform.docx_builder import DEFAULT_MARKER, find_placeholder_run, insert_signature
from sigform.errors import TemplateError


def _document_full_text(document: Document) -> str:
    chunks = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                chunks.extend(paragraph.text for paragraph in cell.paragraphs)
    return "\n".join(chunks)


def _tiny_png_bytes() -> io.BytesIO:
    image = Image.new("RGBA", (30, 15), (255, 0, 0, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def _save_document(document: Document, tmp_path, name: str) -> str:
    path = tmp_path / name
    document.save(str(path))
    return str(path)


def _embedded_media_parts(docx_path: str) -> list[str]:
    with zipfile.ZipFile(docx_path) as archive:
        return [name for name in archive.namelist() if name.startswith("word/media/")]


# ---------------------------------------------------------------------------
# find_placeholder_run
# ---------------------------------------------------------------------------


def test_find_placeholder_run_finds_marker_in_body_paragraph(tmp_path):
    document = Document()
    document.add_paragraph(f"Applicant Signature: {DEFAULT_MARKER}")
    path = _save_document(document, tmp_path, "body.docx")

    reloaded = Document(path)
    run = find_placeholder_run(reloaded)
    assert DEFAULT_MARKER in run.text


def test_find_placeholder_run_finds_marker_in_table_cell(tmp_path):
    document = Document()
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Applicant Signature:"
    table.cell(0, 1).text = DEFAULT_MARKER
    path = _save_document(document, tmp_path, "table.docx")

    reloaded = Document(path)
    run = find_placeholder_run(reloaded)
    assert DEFAULT_MARKER in run.text


def test_find_placeholder_run_missing_marker_raises_template_error(tmp_path):
    document = Document()
    document.add_paragraph("There is no placeholder in this document.")
    path = _save_document(document, tmp_path, "missing.docx")

    with pytest.raises(TemplateError):
        find_placeholder_run(Document(path))


def test_find_placeholder_run_duplicate_marker_raises_template_error(tmp_path):
    document = Document()
    document.add_paragraph(f"First {DEFAULT_MARKER}")
    document.add_paragraph(f"Second {DEFAULT_MARKER}")
    path = _save_document(document, tmp_path, "dup.docx")

    with pytest.raises(TemplateError):
        find_placeholder_run(Document(path))


def test_find_placeholder_run_duplicate_across_body_and_table_raises(tmp_path):
    document = Document()
    document.add_paragraph(DEFAULT_MARKER)
    table = document.add_table(rows=1, cols=1)
    table.cell(0, 0).text = DEFAULT_MARKER
    path = _save_document(document, tmp_path, "dup_mixed.docx")

    with pytest.raises(TemplateError):
        find_placeholder_run(Document(path))


def test_find_placeholder_run_custom_marker(tmp_path):
    document = Document()
    document.add_paragraph("Sign here: [[SIG]]")
    path = _save_document(document, tmp_path, "custom.docx")

    run = find_placeholder_run(Document(path), marker="[[SIG]]")
    assert "[[SIG]]" in run.text


# ---------------------------------------------------------------------------
# insert_signature
# ---------------------------------------------------------------------------


def test_insert_signature_embeds_image_and_removes_marker(tmp_path):
    document = Document()
    document.add_paragraph(f"Applicant Signature: {DEFAULT_MARKER}")
    template_path = _save_document(document, tmp_path, "template.docx")
    output_path = tmp_path / "output.docx"

    insert_signature(template_path, _tiny_png_bytes(), output_path)

    assert output_path.exists()
    result_document = Document(str(output_path))
    assert DEFAULT_MARKER not in _document_full_text(result_document)
    assert _embedded_media_parts(str(output_path)), "expected at least one embedded image part"


def test_insert_signature_preserves_surrounding_text(tmp_path):
    document = Document()
    document.add_paragraph(f"Applicant Signature: {DEFAULT_MARKER} (see above)")
    template_path = _save_document(document, tmp_path, "template.docx")
    output_path = tmp_path / "output.docx"

    insert_signature(template_path, _tiny_png_bytes(), output_path)

    full_text = _document_full_text(Document(str(output_path)))
    assert "Applicant Signature:" in full_text
    assert "(see above)" in full_text
    assert DEFAULT_MARKER not in full_text


def test_insert_signature_missing_marker_raises_template_error(tmp_path):
    document = Document()
    document.add_paragraph("No marker here.")
    template_path = _save_document(document, tmp_path, "template.docx")

    with pytest.raises(TemplateError):
        insert_signature(template_path, _tiny_png_bytes(), tmp_path / "out.docx")


def test_insert_signature_duplicate_marker_raises_template_error(tmp_path):
    document = Document()
    document.add_paragraph(DEFAULT_MARKER)
    document.add_paragraph(DEFAULT_MARKER)
    template_path = _save_document(document, tmp_path, "template.docx")

    with pytest.raises(TemplateError):
        insert_signature(template_path, _tiny_png_bytes(), tmp_path / "out.docx")


def test_insert_signature_creates_missing_output_directory(tmp_path):
    document = Document()
    document.add_paragraph(DEFAULT_MARKER)
    template_path = _save_document(document, tmp_path, "template.docx")
    output_path = tmp_path / "nested" / "deeper" / "output.docx"

    insert_signature(template_path, _tiny_png_bytes(), output_path)

    assert output_path.exists()


def test_insert_signature_respects_custom_image_width(tmp_path):
    from docx.shared import Inches

    document = Document()
    document.add_paragraph(DEFAULT_MARKER)
    template_path = _save_document(document, tmp_path, "template.docx")
    output_path = tmp_path / "out.docx"

    insert_signature(template_path, _tiny_png_bytes(), output_path, image_width_inches=1.5)

    result_document = Document(str(output_path))
    inline_shapes = result_document.inline_shapes
    assert len(inline_shapes) == 1
    assert abs(inline_shapes[0].width - Inches(1.5)) < Inches(0.01)
