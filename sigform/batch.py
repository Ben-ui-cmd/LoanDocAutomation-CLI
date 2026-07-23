from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from sigform.pipeline import STATUS_FAILED, STATUS_OK, STATUS_SKIPPED, ProcessResult, process_one
from sigform.region_config import SignatureRegion

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
MANIFEST_FILENAME = "manifest.json"

REASON_OUTPUT_EXISTS = "output already exists (use --overwrite to replace it)"


def discover_images(folder: str | Path) -> list[Path]:
    """Return every supported image file directly inside ``folder``
    (non-recursive), sorted by name for a deterministic processing order.
    Anything with an unrecognized extension -- or a subdirectory -- is
    silently skipped rather than raising."""
    folder = Path(folder)
    return sorted(
        entry
        for entry in folder.iterdir()
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS
    )


@dataclass
class BatchSummary:
    """The outcome of running :func:`process_folder` over every discovered
    image: the full list of per-file results plus convenience counts."""

    results: list[ProcessResult] = field(default_factory=list)
    manifest_path: Path | None = None

    @property
    def succeeded(self) -> int:
        return sum(1 for r in self.results if r.status == STATUS_OK)

    @property
    def skipped(self) -> int:
        return sum(1 for r in self.results if r.status == STATUS_SKIPPED)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.status == STATUS_FAILED)

    @property
    def total(self) -> int:
        return len(self.results)


def _manifest_entry(result: ProcessResult) -> dict:
    return {
        "input": str(result.input_path),
        "output": str(result.output_path) if result.output_path is not None else None,
        "status": result.status,
        "error": result.error,
    }


def _write_manifest(output_dir: Path, summary: BatchSummary) -> Path:
    manifest_path = output_dir / MANIFEST_FILENAME
    payload = {
        "total": summary.total,
        "succeeded": summary.succeeded,
        "skipped": summary.skipped,
        "failed": summary.failed,
        "files": [_manifest_entry(result) for result in summary.results],
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def process_folder(
    input_dir: str | Path,
    template_path: str | Path,
    region: SignatureRegion,
    output_dir: str | Path,
    overwrite: bool = False,
    keep_intermediate_crops: bool = False,
) -> BatchSummary:
    """Run every supported image found (non-recursively) in ``input_dir``
    through :func:`sigform.pipeline.process_one`, continuing past any
    single file's failure, and write a ``manifest.json`` summary to
    ``output_dir``.

    Each output is named after its input's stem (``scan_01.png`` ->
    ``scan_01.docx``). Two behaviors are kept deliberately distinct:

    - A name collision *within this run* (two different input stems that
      happen to produce the same output name is not really possible, but
      two inputs sharing a stem with different extensions, e.g.
      ``form.png`` and ``form.jpg``, do) is resolved by appending
      ``_1``, ``_2``, ... so one run never silently clobbers a sibling
      result of the same run.
    - An output file that already existed in ``output_dir`` *before this
      run started* is left untouched (the corresponding input is skipped)
      unless ``overwrite=True``, in which case it is replaced in place
      rather than renamed.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pre_existing_names = {entry.name for entry in output_dir.iterdir() if entry.is_file()}
    used_names: set[str] = set()

    summary = BatchSummary()

    for image_path in discover_images(input_dir):
        base_name = f"{image_path.stem}.docx"

        if base_name in pre_existing_names and base_name not in used_names and not overwrite:
            logger.info("process_folder: skipping '%s', %s", image_path, REASON_OUTPUT_EXISTS)
            summary.results.append(
                ProcessResult(
                    input_path=image_path,
                    output_path=output_dir / base_name,
                    status=STATUS_SKIPPED,
                    error=REASON_OUTPUT_EXISTS,
                )
            )
            continue

        name = base_name
        counter = 1
        while name in used_names:
            name = f"{image_path.stem}_{counter}.docx"
            counter += 1
        used_names.add(name)

        output_path = output_dir / name
        result = process_one(
            image_path,
            template_path,
            region,
            output_path,
            keep_intermediate_crops=keep_intermediate_crops,
        )
        summary.results.append(result)

    summary.manifest_path = _write_manifest(output_dir, summary)
    return summary
