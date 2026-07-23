from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable

import cv2

from sigform.batch import discover_images, process_folder
from sigform.errors import FormDetectionError, SigFormError
from sigform.imaging import deskew_form
from sigform.pipeline import STATUS_FAILED, STATUS_OK, STATUS_SKIPPED
from sigform.region_config import load_region_config
from sigform.signature import locate_signature_roi
from sigform.template_builder import DEFAULT_TEMPLATE_PATH, build_default_template
from sigform.utils.logging_setup import DEFAULT_LOG_DIR, setup_logging
from sigform.utils.validators import (
    ValidationError,
    validate_image_file,
    validate_input_dir,
    validate_output_dir,
    validate_padding_ratio,
    validate_template_path,
)

logger = logging.getLogger(__name__)

DEFAULT_REGION_CONFIG_PATH = Path("config") / "loan_form_region.json"

ROI_RECTANGLE_COLOR_BGR = (0, 0, 255)
ROI_RECTANGLE_THICKNESS = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sigform",
        description=(
            "Batch-extract handwritten signatures from scanned paper forms "
            "and insert them into a docx template."
        ),
    )
    parser.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help="Directory to write the log file to (default: logs/).",
    )
    subparsers = parser.add_subparsers(dest="command")

    process_parser = subparsers.add_parser(
        "process",
        help="Process a folder of scanned form images into filled-in docx files.",
    )
    process_parser.add_argument(
        "--input", required=True, help="Folder containing scanned form images."
    )
    process_parser.add_argument(
        "--template",
        default=str(DEFAULT_TEMPLATE_PATH),
        help=f"Docx template with a '{{{{signature}}}}' placeholder (default: {DEFAULT_TEMPLATE_PATH}).",
    )
    process_parser.add_argument(
        "--output",
        default="output",
        help="Folder to write filled-in .docx files and manifest.json to (default: output/).",
    )
    process_parser.add_argument(
        "--region-config",
        default=str(DEFAULT_REGION_CONFIG_PATH),
        help=(
            "JSON file describing where the signature lives on the page "
            f"(default: {DEFAULT_REGION_CONFIG_PATH})."
        ),
    )
    process_parser.add_argument(
        "--padding-ratio",
        default=None,
        help="Override the region config's padding ratio (0..1) for this run.",
    )
    process_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files instead of skipping them.",
    )
    process_parser.add_argument(
        "--keep-intermediate-crops",
        action="store_true",
        help="Also save each signature's intermediate color crop and ink mask (for calibration).",
    )
    process_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List what would be processed without writing any files.",
    )

    build_template_parser = subparsers.add_parser(
        "build-template", help="Generate the default loan-application docx template."
    )
    build_template_parser.add_argument(
        "--output",
        default=str(DEFAULT_TEMPLATE_PATH),
        help=f"Where to write the generated template (default: {DEFAULT_TEMPLATE_PATH}).",
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Draw the computed signature region on one deskewed scan, for visual calibration.",
    )
    inspect_parser.add_argument(
        "--image", required=True, help="Path to a single scanned form image."
    )
    inspect_parser.add_argument(
        "--region-config",
        default=str(DEFAULT_REGION_CONFIG_PATH),
        help=f"JSON region config to visualize (default: {DEFAULT_REGION_CONFIG_PATH}).",
    )
    inspect_parser.add_argument(
        "--output", required=True, help="Where to save the annotated preview image."
    )

    return parser


def print_overview(parser: argparse.ArgumentParser) -> None:
    print("No command given -- here's what sigform can do:")
    print()
    parser.print_help()


def handle_process(args: argparse.Namespace) -> int:
    input_dir = validate_input_dir(args.input)
    template_path = validate_template_path(args.template)
    region = load_region_config(args.region_config)

    if args.padding_ratio is not None:
        ratio = validate_padding_ratio(args.padding_ratio)
        region = replace(region, padding_ratio=ratio)

    images = discover_images(input_dir)

    if args.dry_run:
        print(
            f"Dry run: {len(images)} image(s) found in '{input_dir}'; no files will be written."
        )
        for image_path in images:
            print(f"  would process: {image_path.name} -> {image_path.stem}.docx")
        return 0

    output_dir = validate_output_dir(args.output)

    summary = process_folder(
        input_dir,
        template_path,
        region,
        output_dir,
        overwrite=args.overwrite,
        keep_intermediate_crops=args.keep_intermediate_crops,
    )

    for result in summary.results:
        name = result.input_path.name
        if result.status == STATUS_OK:
            print(f"OK       {name} -> {result.output_path.name}")
        elif result.status == STATUS_SKIPPED:
            print(f"SKIPPED  {name} ({result.error})")
        else:
            print(f"FAILED   {name}: {result.error}")

    print(f"{summary.succeeded} succeeded, {summary.failed} failed ({summary.skipped} skipped)")
    print(f"Manifest written to '{summary.manifest_path}'.")

    return 1 if summary.failed > 0 else 0


def handle_build_template(args: argparse.Namespace) -> int:
    output_path = Path(args.output)
    if output_path.exists() and output_path.is_dir():
        raise ValidationError(f"'{output_path}' is a directory, not a file path.")

    written_path = build_default_template(output_path)
    print(f"Template written to '{written_path}'.")
    return 0


def handle_inspect(args: argparse.Namespace) -> int:
    image_path = validate_image_file(args.image)
    region = load_region_config(args.region_config)

    output_path = Path(args.output)
    if output_path.exists() and output_path.is_dir():
        raise ValidationError(f"'{output_path}' is a directory, not a file path.")

    image = cv2.imread(str(image_path))
    if image is None:
        raise FormDetectionError(
            f"Could not read image file '{image_path}' "
            "(unsupported format, corrupt file, or path does not exist)."
        )

    deskewed = deskew_form(image, region.canonical_width, region.canonical_height)
    x1, y1, x2, y2 = locate_signature_roi(deskewed, region)

    annotated = deskewed.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), ROI_RECTANGLE_COLOR_BGR, ROI_RECTANGLE_THICKNESS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated)
    print(f"ROI preview written to '{output_path}'.")
    return 0


COMMAND_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "process": handle_process,
    "build-template": handle_build_template,
    "inspect": handle_inspect,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    setup_logging(args.log_dir)

    if args.command is None:
        print_overview(parser)
        return 0

    logger.info("Dispatching '%s' command", args.command)

    try:
        return COMMAND_HANDLERS[args.command](args)
    except SigFormError as err:
        logger.error(str(err))
        print(f"Error: {err}", file=sys.stderr)
        return 1
