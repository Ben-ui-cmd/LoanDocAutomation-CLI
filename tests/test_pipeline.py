from __future__ import annotations

import zipfile

import cv2
import pytest

from sigform.pipeline import STATUS_FAILED, STATUS_OK, STATUS_SKIPPED, ProcessResult, process_one
from sigform.region_config import SignatureRegion
from sigform.template_builder import build_default_template
from tests.fixtures.synthetic_form import apply_scan_artifacts, build_synthetic_scan


def _region_for(scan, padding_ratio: float = 0.15) -> SignatureRegion:
    x, y, w, h = scan.region
    return SignatureRegion(
        x=x, y=y, w=w, h=h, canonical_width=scan.width, canonical_height=scan.height, padding_ratio=padding_ratio
    )


def _embedded_media_parts(docx_path) -> list[str]:
    with zipfile.ZipFile(docx_path) as archive:
        return [name for name in archive.namelist() if name.startswith("word/media/")]


@pytest.fixture
def template_path(tmp_path):
    path = tmp_path / "template.docx"
    build_default_template(path)
    return path


def test_process_one_succeeds_end_to_end_on_degraded_scan(tmp_path, template_path):
    scan = build_synthetic_scan()
    degraded = apply_scan_artifacts(
        scan.image, rotation_deg=4.0, blur_ksize=3, noise_sigma=5.0, jpeg_quality=80
    )
    image_path = tmp_path / "scan.jpg"
    cv2.imwrite(str(image_path), degraded)

    output_path = tmp_path / "output.docx"
    region = _region_for(scan)

    result = process_one(image_path, template_path, region, output_path)

    assert isinstance(result, ProcessResult)
    assert result.status == STATUS_OK
    assert result.success is True
    assert result.output_path == output_path
    assert output_path.exists()
    assert _embedded_media_parts(str(output_path)), "expected an embedded signature image"


def test_process_one_returns_failed_result_for_missing_input(tmp_path, template_path):
    scan = build_synthetic_scan()
    region = _region_for(scan)
    missing_path = tmp_path / "does_not_exist.png"

    result = process_one(missing_path, template_path, region, tmp_path / "out.docx")

    assert result.status == STATUS_FAILED
    assert result.success is False
    assert result.output_path is None
    assert result.error is not None
    assert not (tmp_path / "out.docx").exists()


def test_process_one_returns_failed_result_for_corrupt_input(tmp_path, template_path):
    scan = build_synthetic_scan()
    region = _region_for(scan)
    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"this is not a real image file")

    result = process_one(corrupt_path, template_path, region, tmp_path / "out.docx")

    assert result.status == STATUS_FAILED
    assert result.success is False
    assert not (tmp_path / "out.docx").exists()


def test_process_one_does_not_raise_for_corrupt_input(tmp_path, template_path):
    """The whole point of process_one is that batch processing can
    continue past one bad file -- it must never propagate an exception."""
    scan = build_synthetic_scan()
    region = _region_for(scan)
    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"\x00\x01\x02garbage")

    try:
        result = process_one(corrupt_path, template_path, region, tmp_path / "out.docx")
    except Exception as exc:  # pragma: no cover - the assertion below is the real check
        pytest.fail(f"process_one raised instead of returning a failed result: {exc}")

    assert result.status == STATUS_FAILED


def test_process_one_returns_skipped_result_when_no_signature_present(tmp_path, template_path):
    # No border drawn: at this canvas size the default border sits close
    # enough to the default signature region's padded ROI that leaving it
    # in would give the blanked-out region something else to "detect".
    scan = build_synthetic_scan(draw_border=False, signature_region=(0.55, 0.82, 0.35, 0.1))
    # Blank out the signature area entirely so nothing survives extraction.
    x, y, w, h = scan.region
    px1, py1 = int(x * scan.width), int(y * scan.height)
    px2, py2 = int((x + w) * scan.width), int((y + h) * scan.height)
    scan.image[py1:py2, px1:px2] = 255

    image_path = tmp_path / "blank_signature.png"
    cv2.imwrite(str(image_path), scan.image)

    region = _region_for(scan)
    output_path = tmp_path / "out.docx"

    result = process_one(image_path, template_path, region, output_path)

    assert result.status == STATUS_SKIPPED
    assert result.success is False
    assert result.output_path is None
    assert not output_path.exists()


def test_process_one_bad_template_returns_failed_result(tmp_path):
    scan = build_synthetic_scan()
    image_path = tmp_path / "scan.png"
    cv2.imwrite(str(image_path), scan.image)

    bad_template = tmp_path / "no_marker.docx"
    from docx import Document

    Document().save(str(bad_template))  # no {{signature}} placeholder anywhere

    region = _region_for(scan)
    result = process_one(image_path, bad_template, region, tmp_path / "out.docx")

    assert result.status == STATUS_FAILED
    assert "signature" in result.error.lower() or "placeholder" in result.error.lower()


def test_process_one_keep_intermediate_crops_writes_extra_files(tmp_path, template_path):
    scan = build_synthetic_scan()
    image_path = tmp_path / "scan.png"
    cv2.imwrite(str(image_path), scan.image)

    region = _region_for(scan)
    output_path = tmp_path / "out.docx"

    result = process_one(
        image_path, template_path, region, output_path, keep_intermediate_crops=True
    )

    assert result.status == STATUS_OK
    crop_path = tmp_path / "out_signature_crop.png"
    mask_path = tmp_path / "out_signature_mask.png"
    assert crop_path.exists()
    assert mask_path.exists()


def test_process_one_without_keep_intermediate_crops_does_not_write_extra_files(
    tmp_path, template_path
):
    scan = build_synthetic_scan()
    image_path = tmp_path / "scan.png"
    cv2.imwrite(str(image_path), scan.image)

    region = _region_for(scan)
    output_path = tmp_path / "out.docx"

    process_one(image_path, template_path, region, output_path)

    assert not (tmp_path / "out_signature_crop.png").exists()
    assert not (tmp_path / "out_signature_mask.png").exists()
