from __future__ import annotations

import json

import cv2
import pytest
from docx import Document

from sigform.batch import discover_images, process_folder
from sigform.pipeline import STATUS_FAILED, STATUS_OK, STATUS_SKIPPED
from sigform.region_config import SignatureRegion
from sigform.template_builder import build_default_template
from tests.fixtures.synthetic_form import build_synthetic_scan


def _region_for(scan, padding_ratio: float = 0.15) -> SignatureRegion:
    x, y, w, h = scan.region
    return SignatureRegion(
        x=x, y=y, w=w, h=h, canonical_width=scan.width, canonical_height=scan.height, padding_ratio=padding_ratio
    )


@pytest.fixture
def template_path(tmp_path):
    path = tmp_path / "template.docx"
    build_default_template(path)
    return path


# ---------------------------------------------------------------------------
# discover_images
# ---------------------------------------------------------------------------


def test_discover_images_finds_supported_extensions_only(tmp_path):
    for name in ("a.png", "b.jpg", "c.jpeg", "d.tif", "e.tiff", "notes.txt", "readme.md"):
        (tmp_path / name).write_bytes(b"fake bytes")

    found = discover_images(tmp_path)
    found_names = {p.name for p in found}

    assert found_names == {"a.png", "b.jpg", "c.jpeg", "d.tif", "e.tiff"}


def test_discover_images_is_case_insensitive_on_extension(tmp_path):
    (tmp_path / "SCAN.PNG").write_bytes(b"fake")
    (tmp_path / "scan.JPG").write_bytes(b"fake")

    found_names = {p.name for p in discover_images(tmp_path)}
    assert found_names == {"SCAN.PNG", "scan.JPG"}


def test_discover_images_ignores_subdirectories(tmp_path):
    (tmp_path / "real.png").write_bytes(b"fake")
    subdir = tmp_path / "subfolder.png"  # a directory that happens to end in .png
    subdir.mkdir()

    found_names = {p.name for p in discover_images(tmp_path)}
    assert found_names == {"real.png"}


def test_discover_images_returns_sorted_order(tmp_path):
    for name in ("c.png", "a.png", "b.png"):
        (tmp_path / name).write_bytes(b"fake")

    found_names = [p.name for p in discover_images(tmp_path)]
    assert found_names == ["a.png", "b.png", "c.png"]


# ---------------------------------------------------------------------------
# process_folder
# ---------------------------------------------------------------------------


def test_process_folder_processes_real_images_and_writes_manifest(tmp_path, template_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"

    scan = build_synthetic_scan()
    cv2.imwrite(str(input_dir / "form_a.png"), scan.image)
    cv2.imwrite(str(input_dir / "form_b.png"), scan.image)
    (input_dir / "ignore_me.txt").write_text("not an image", encoding="utf-8")

    region = _region_for(scan)
    summary = process_folder(input_dir, template_path, region, output_dir)

    assert summary.total == 2  # the .txt file must never reach process_one
    assert summary.succeeded == 2
    assert summary.failed == 0
    assert (output_dir / "form_a.docx").exists()
    assert (output_dir / "form_b.docx").exists()

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total"] == 2
    assert manifest["succeeded"] == 2
    assert len(manifest["files"]) == 2


def test_process_folder_names_outputs_after_input_stem(tmp_path, template_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"

    scan = build_synthetic_scan()
    cv2.imwrite(str(input_dir / "applicant_007.png"), scan.image)

    region = _region_for(scan)
    process_folder(input_dir, template_path, region, output_dir)

    assert (output_dir / "applicant_007.docx").exists()


def test_process_folder_handles_filename_collisions(tmp_path, template_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"

    scan = build_synthetic_scan()
    # Same stem, different extensions -- a real collision within one run.
    cv2.imwrite(str(input_dir / "form.png"), scan.image)
    cv2.imwrite(str(input_dir / "form.jpg"), scan.image)

    region = _region_for(scan)
    summary = process_folder(input_dir, template_path, region, output_dir)

    assert summary.succeeded == 2
    assert (output_dir / "form.docx").exists()
    assert (output_dir / "form_1.docx").exists()


def test_process_folder_skips_preexisting_output_when_overwrite_false(tmp_path, template_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    scan = build_synthetic_scan()
    cv2.imwrite(str(input_dir / "form.png"), scan.image)

    preexisting_path = output_dir / "form.docx"
    Document().save(str(preexisting_path))
    original_bytes = preexisting_path.read_bytes()

    region = _region_for(scan)
    summary = process_folder(input_dir, template_path, region, output_dir, overwrite=False)

    assert summary.skipped == 1
    assert summary.results[0].status == STATUS_SKIPPED
    # The pre-existing file must be left completely untouched.
    assert preexisting_path.read_bytes() == original_bytes


def test_process_folder_overwrites_preexisting_output_when_overwrite_true(tmp_path, template_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    scan = build_synthetic_scan()
    cv2.imwrite(str(input_dir / "form.png"), scan.image)

    preexisting_path = output_dir / "form.docx"
    Document().save(str(preexisting_path))
    original_bytes = preexisting_path.read_bytes()

    region = _region_for(scan)
    summary = process_folder(input_dir, template_path, region, output_dir, overwrite=True)

    assert summary.succeeded == 1
    assert preexisting_path.read_bytes() != original_bytes


def test_process_folder_continues_past_a_failing_file(tmp_path, template_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"

    scan = build_synthetic_scan()
    cv2.imwrite(str(input_dir / "good.png"), scan.image)
    (input_dir / "corrupt.png").write_bytes(b"not a real image")

    region = _region_for(scan)
    summary = process_folder(input_dir, template_path, region, output_dir)

    assert summary.total == 2
    assert summary.succeeded == 1
    assert summary.failed == 1
    assert (output_dir / "good.docx").exists()
    assert not (output_dir / "corrupt.docx").exists()


def test_process_folder_empty_input_dir_produces_empty_summary(tmp_path, template_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"

    scan = build_synthetic_scan()
    region = _region_for(scan)
    summary = process_folder(input_dir, template_path, region, output_dir)

    assert summary.total == 0
    assert summary.succeeded == 0
    assert summary.failed == 0
    assert (output_dir / "manifest.json").exists()


def test_process_folder_keep_intermediate_crops_passthrough(tmp_path, template_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"

    scan = build_synthetic_scan()
    cv2.imwrite(str(input_dir / "form.png"), scan.image)

    region = _region_for(scan)
    process_folder(input_dir, template_path, region, output_dir, keep_intermediate_crops=True)

    assert (output_dir / "form_signature_crop.png").exists()
    assert (output_dir / "form_signature_mask.png").exists()
