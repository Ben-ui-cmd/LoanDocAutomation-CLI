from __future__ import annotations

import json

import cv2
import pytest

from sigform import cli
from sigform.batch import BatchSummary
from sigform.errors import ConfigError
from sigform.pipeline import STATUS_FAILED, STATUS_OK, STATUS_SKIPPED, ProcessResult
from tests.fixtures.synthetic_form import build_synthetic_scan


@pytest.fixture(autouse=True)
def _no_real_logging(monkeypatch, tmp_path):
    # Every CLI test still passes through setup_logging (it's called
    # unconditionally in main()) -- redirect it to a throwaway directory so
    # tests never touch the repo's real logs/ folder.
    monkeypatch.setattr(cli, "setup_logging", lambda log_dir: tmp_path / "unused.log")


def _make_template(tmp_path):
    from sigform.template_builder import build_default_template

    path = tmp_path / "template.docx"
    build_default_template(path)
    return path


def _make_region_config(tmp_path, **overrides):
    data = {
        "x": 0.55,
        "y": 0.82,
        "w": 0.35,
        "h": 0.1,
        "padding_ratio": 0.15,
        "canonical_width": 620,
        "canonical_height": 877,
    }
    data.update(overrides)
    path = tmp_path / "region.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# top-level parser / overview / exit codes
# ---------------------------------------------------------------------------


def test_build_parser_has_expected_prog_name():
    parser = cli.build_parser()
    assert parser.prog == "sigform"


def test_main_with_no_args_prints_overview_and_returns_zero(capsys):
    code = cli.main([])
    captured = capsys.readouterr()
    assert code == 0
    for name in ("process", "build-template", "inspect"):
        assert name in captured.out


def test_main_help_exits_zero():
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])
    assert exc_info.value.code == 0


def test_main_unknown_subcommand_exits_two():
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["bogus"])
    assert exc_info.value.code == 2


def test_process_missing_required_input_exits_two():
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["process"])
    assert exc_info.value.code == 2


def test_inspect_missing_required_args_exits_two():
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["inspect"])
    assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# process: validation error paths (exit 1, clear message)
# ---------------------------------------------------------------------------


def test_process_nonexistent_input_dir_exits_one_with_message(tmp_path, capsys):
    template_path = _make_template(tmp_path)
    code = cli.main(
        ["process", "--input", str(tmp_path / "does_not_exist"), "--template", str(template_path)]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "Error:" in captured.err


def test_process_nonexistent_template_exits_one_with_message(tmp_path, capsys):
    input_dir = tmp_path / "scans"
    input_dir.mkdir()
    code = cli.main(
        ["process", "--input", str(input_dir), "--template", str(tmp_path / "missing.docx")]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "Error:" in captured.err


def test_process_bad_region_config_exits_one_with_message(tmp_path, capsys):
    input_dir = tmp_path / "scans"
    input_dir.mkdir()
    template_path = _make_template(tmp_path)
    bad_region_path = tmp_path / "bad_region.json"
    bad_region_path.write_text(json.dumps({"x": 2.0}), encoding="utf-8")

    code = cli.main(
        [
            "process",
            "--input",
            str(input_dir),
            "--template",
            str(template_path),
            "--region-config",
            str(bad_region_path),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "Error:" in captured.err


def test_process_bad_padding_ratio_exits_one_with_message(tmp_path, capsys):
    input_dir = tmp_path / "scans"
    input_dir.mkdir()
    template_path = _make_template(tmp_path)
    region_path = _make_region_config(tmp_path)

    code = cli.main(
        [
            "process",
            "--input",
            str(input_dir),
            "--template",
            str(template_path),
            "--region-config",
            str(region_path),
            "--padding-ratio",
            "3.0",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "Error:" in captured.err


# ---------------------------------------------------------------------------
# process: --dry-run never writes files, never calls process_folder
# ---------------------------------------------------------------------------


def test_process_dry_run_never_calls_process_folder(tmp_path, capsys, monkeypatch):
    input_dir = tmp_path / "scans"
    input_dir.mkdir()
    (input_dir / "a.png").write_bytes(b"fake")
    template_path = _make_template(tmp_path)
    region_path = _make_region_config(tmp_path)
    output_dir = tmp_path / "output"

    calls = []
    monkeypatch.setattr(cli, "process_folder", lambda *a, **k: calls.append((a, k)))

    code = cli.main(
        [
            "process",
            "--input",
            str(input_dir),
            "--template",
            str(template_path),
            "--region-config",
            str(region_path),
            "--output",
            str(output_dir),
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()

    assert code == 0
    assert calls == []
    assert not output_dir.exists()
    assert "a.png" in captured.out


def test_process_dry_run_reports_image_count(tmp_path, capsys, monkeypatch):
    input_dir = tmp_path / "scans"
    input_dir.mkdir()
    (input_dir / "a.png").write_bytes(b"fake")
    (input_dir / "b.jpg").write_bytes(b"fake")
    (input_dir / "notes.txt").write_bytes(b"fake")
    template_path = _make_template(tmp_path)
    region_path = _make_region_config(tmp_path)

    monkeypatch.setattr(cli, "process_folder", lambda *a, **k: (_ for _ in ()).throw(AssertionError))

    code = cli.main(
        [
            "process",
            "--input",
            str(input_dir),
            "--template",
            str(template_path),
            "--region-config",
            str(region_path),
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "2 image(s)" in captured.out


# ---------------------------------------------------------------------------
# process: success/failure paths, with process_folder monkeypatched so
# these tests never do real image processing.
# ---------------------------------------------------------------------------


def _fake_result(name: str, status: str, output=None, error=None) -> ProcessResult:
    from pathlib import Path

    return ProcessResult(
        input_path=Path(name),
        output_path=Path(output) if output else None,
        status=status,
        error=error,
    )


def test_process_all_succeed_returns_zero_and_prints_summary(tmp_path, capsys, monkeypatch):
    input_dir = tmp_path / "scans"
    input_dir.mkdir()
    template_path = _make_template(tmp_path)
    region_path = _make_region_config(tmp_path)

    summary = BatchSummary(
        results=[_fake_result("a.png", STATUS_OK, output="out/a.docx")],
        manifest_path=tmp_path / "output" / "manifest.json",
    )
    monkeypatch.setattr(cli, "process_folder", lambda *a, **k: summary)

    code = cli.main(
        [
            "process",
            "--input",
            str(input_dir),
            "--template",
            str(template_path),
            "--region-config",
            str(region_path),
            "--output",
            str(tmp_path / "output"),
        ]
    )
    captured = capsys.readouterr()

    assert code == 0
    assert "OK" in captured.out
    assert "1 succeeded, 0 failed" in captured.out


def test_process_some_failed_returns_one_and_prints_reasons(tmp_path, capsys, monkeypatch):
    input_dir = tmp_path / "scans"
    input_dir.mkdir()
    template_path = _make_template(tmp_path)
    region_path = _make_region_config(tmp_path)

    summary = BatchSummary(
        results=[
            _fake_result("a.png", STATUS_OK, output="out/a.docx"),
            _fake_result("b.png", STATUS_FAILED, error="could not read image"),
            _fake_result("c.png", STATUS_SKIPPED, error="no signature detected"),
        ],
        manifest_path=tmp_path / "output" / "manifest.json",
    )
    monkeypatch.setattr(cli, "process_folder", lambda *a, **k: summary)

    code = cli.main(
        [
            "process",
            "--input",
            str(input_dir),
            "--template",
            str(template_path),
            "--region-config",
            str(region_path),
            "--output",
            str(tmp_path / "output"),
        ]
    )
    captured = capsys.readouterr()

    assert code == 1
    assert "FAILED" in captured.out
    assert "could not read image" in captured.out
    assert "SKIPPED" in captured.out
    assert "no signature detected" in captured.out
    assert "1 succeeded, 1 failed" in captured.out


def test_process_passes_overwrite_and_keep_crops_flags_through(tmp_path, monkeypatch):
    input_dir = tmp_path / "scans"
    input_dir.mkdir()
    template_path = _make_template(tmp_path)
    region_path = _make_region_config(tmp_path)

    captured_kwargs = {}

    def fake_process_folder(input_dir_arg, template_arg, region_arg, output_arg, **kwargs):
        captured_kwargs.update(kwargs)
        return BatchSummary(results=[], manifest_path=None)

    monkeypatch.setattr(cli, "process_folder", fake_process_folder)

    cli.main(
        [
            "process",
            "--input",
            str(input_dir),
            "--template",
            str(template_path),
            "--region-config",
            str(region_path),
            "--output",
            str(tmp_path / "output"),
            "--overwrite",
            "--keep-intermediate-crops",
        ]
    )

    assert captured_kwargs["overwrite"] is True
    assert captured_kwargs["keep_intermediate_crops"] is True


def test_process_padding_ratio_override_reaches_process_folder(tmp_path, monkeypatch):
    input_dir = tmp_path / "scans"
    input_dir.mkdir()
    template_path = _make_template(tmp_path)
    region_path = _make_region_config(tmp_path, padding_ratio=0.15)

    captured_region = {}

    def fake_process_folder(input_dir_arg, template_arg, region_arg, output_arg, **kwargs):
        captured_region["region"] = region_arg
        return BatchSummary(results=[], manifest_path=None)

    monkeypatch.setattr(cli, "process_folder", fake_process_folder)

    cli.main(
        [
            "process",
            "--input",
            str(input_dir),
            "--template",
            str(template_path),
            "--region-config",
            str(region_path),
            "--output",
            str(tmp_path / "output"),
            "--padding-ratio",
            "0.4",
        ]
    )

    assert captured_region["region"].padding_ratio == 0.4


# ---------------------------------------------------------------------------
# build-template
# ---------------------------------------------------------------------------


def test_build_template_writes_real_file(tmp_path, capsys):
    output_path = tmp_path / "generated.docx"
    code = cli.main(["build-template", "--output", str(output_path)])
    captured = capsys.readouterr()

    assert code == 0
    assert output_path.exists()
    assert "Template written" in captured.out


def test_build_template_output_is_directory_exits_one(tmp_path, capsys):
    code = cli.main(["build-template", "--output", str(tmp_path)])
    captured = capsys.readouterr()
    assert code == 1
    assert "Error:" in captured.err


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


def test_inspect_writes_annotated_preview(tmp_path, capsys):
    scan = build_synthetic_scan()
    image_path = tmp_path / "scan.png"
    cv2.imwrite(str(image_path), scan.image)
    region_path = _make_region_config(tmp_path)
    output_path = tmp_path / "preview.png"

    code = cli.main(
        [
            "inspect",
            "--image",
            str(image_path),
            "--region-config",
            str(region_path),
            "--output",
            str(output_path),
        ]
    )
    captured = capsys.readouterr()

    assert code == 0
    assert output_path.exists()
    assert "ROI preview written" in captured.out


def test_inspect_missing_image_exits_one_with_message(tmp_path, capsys):
    region_path = _make_region_config(tmp_path)
    code = cli.main(
        [
            "inspect",
            "--image",
            str(tmp_path / "missing.png"),
            "--region-config",
            str(region_path),
            "--output",
            str(tmp_path / "preview.png"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "Error:" in captured.err


def test_inspect_corrupt_image_exits_one_with_message(tmp_path, capsys):
    region_path = _make_region_config(tmp_path)
    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"not an image")

    code = cli.main(
        [
            "inspect",
            "--image",
            str(corrupt_path),
            "--region-config",
            str(region_path),
            "--output",
            str(tmp_path / "preview.png"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "Error:" in captured.err
