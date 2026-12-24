#!/usr/bin/env python3
"""Run the RoomVision assisted-measurement pipeline on one video.

The pipeline runs:
  video -> vision assets -> sparse SfM -> optional reference scale calibration
  -> optional room dimension estimate -> user-confirmed dimensions -> GLB.

Examples:
    .venv/bin/python backend/script.py
    .venv/bin/python backend/script.py --ref-frame frame_0006 \\
        --ref-point-a 100,200 --ref-point-b 400,200 --ref-length-ft 3.0
    .venv/bin/python backend/script.py --width-ft 10 --length-ft 20 --height-ft 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make `app` importable without setting PYTHONPATH.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pydantic import ValidationError

from app.schemas import (  # noqa: E402
    CalibrationRequest,
    DimensionMeasurement,
    MeasurementSource,
    PixelPoint,
    ReferenceCalibration,
    RoomDimensions,
)
from app.services.room_estimation import estimate_room_dimensions  # noqa: E402
from app.services.scene_generator import GeometryError, generate_scene  # noqa: E402
from app.services.sfm_reconstruction import reconstruct_sparse_scene  # noqa: E402
from app.services.video_processor import (  # noqa: E402
    VideoProcessingError,
    process_video,
)
from app.services.visual_reconstruction import process_visual_assets  # noqa: E402
from app.units import (  # noqa: E402
    FEET_PER_METER,
    feet_to_meters,
    format_feet,
)


def prompt_positive_float(label: str) -> float:
    while True:
        raw = input(f"{label}: ").strip()
        try:
            number = float(raw)
        except ValueError:
            print("Please enter a number.")
            continue
        if number > 0:
            return number
        print("Please enter a positive number.")


def prompt_optional_reference(
    registered_frame_ids: list[str],
    frame_paths: dict[str, Path],
) -> ReferenceCalibration | None:
    """Interactively gather an optional two-point reference measurement."""

    if not registered_frame_ids:
        return None

    print()
    print("Optional reference calibration for metric scale.")
    print("Registered frames (choose two textured points visible in one frame):")
    for frame_id in registered_frame_ids:
        path = frame_paths.get(frame_id)
        print(f"  {frame_id}: {path if path else '<image path unknown>'}")

    frame_id = input(
        f"Reference frame_id (blank to skip; e.g. {registered_frame_ids[0]}): "
    ).strip()
    if not frame_id:
        return None

    def parse_point(label: str) -> PixelPoint:
        raw = input(f"{label} pixel as x,y (e.g. 120,500): ").strip()
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) != 2:
            raise ValueError(f"{label} must be entered as x,y")
        x_px, y_px = float(parts[0]), float(parts[1])
        if x_px < 0 or y_px < 0:
            raise ValueError(f"{label} pixel coordinates must be non-negative")
        return PixelPoint(x_px=x_px, y_px=y_px)

    point_a = parse_point("Point A")
    point_b = parse_point("Point B")
    known_length_ft = prompt_positive_float(
        "Known real distance between Point A and Point B in feet"
    )
    return ReferenceCalibration(
        frame_id=frame_id,
        point_a=point_a,
        point_b=point_b,
        known_length_m=feet_to_meters(known_length_ft),
        source=MeasurementSource.USER_MEASURED,
    )


def resolve_manual_dimension(
    name: str,
    value_m: float | None,
    value_ft: float | None,
) -> tuple[float, MeasurementSource]:
    """Resolve user-confirmed dimensions in meters; prompt in feet if absent."""

    if value_m is not None and value_ft is not None:
        raise ValueError(f"Provide only one of --{name}-m or --{name}-ft")
    if value_m is not None:
        return value_m, MeasurementSource.USER_MEASURED
    if value_ft is not None:
        return feet_to_meters(value_ft), MeasurementSource.USER_MEASURED
    feet = prompt_positive_float(f"Enter measured room {name} in feet")
    return feet_to_meters(feet), MeasurementSource.USER_MEASURED


def print_room_estimate(estimate) -> None:
    print()
    print(
        "Room estimate (UNVERIFIED vision_estimated; "
        f"saved in {estimate.room_id}: room_estimation.json):"
    )
    dims = estimate.dimensions
    assert dims is not None
    for label, item in (
        ("Width", dims.width),
        ("Length", dims.length),
        ("Height", dims.height),
    ):
        uncertainty_ft = item.uncertainty_m * FEET_PER_METER
        print(
            f"  {label}: {format_feet(item.value_m)} ({item.value_m:.3f} m) "
            f"+/- {item.uncertainty_m:.3f} m ({uncertainty_ft:.2f} ft) "
            f"[{item.source.value}, verified={item.verified}]"
        )
    print(f"  Points used: {estimate.points_used}/{estimate.points_total}")
    for warning in estimate.warnings:
        print("  Estimation warning:", warning.code, "-", warning.message)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run RoomVision video, vision, SfM and geometry pipeline."
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=PROJECT_ROOT / "roomtour.mp4",
        help="Path to the room walkthrough video (default: repo/roomtour.mp4).",
    )
    parser.add_argument("--room-id", default="demo-room")
    parser.add_argument(
        "--fov-deg",
        type=float,
        default=65.0,
        help="Assumed horizontal FOV in degrees for approximate intrinsics (default 65).",
    )
    parser.add_argument(
        "--ref-frame",
        default=None,
        help="Extracted frame_id containing both reference points (e.g. frame_0006).",
    )
    parser.add_argument(
        "--ref-point-a",
        default=None,
        help="Reference point A pixel coordinates as x,y.",
    )
    parser.add_argument(
        "--ref-point-b",
        default=None,
        help="Reference point B pixel coordinates as x,y.",
    )
    parser.add_argument(
        "--ref-length-ft",
        type=float,
        default=None,
        help="Known real-world distance between reference points in feet.",
    )
    parser.add_argument(
        "--width-ft", type=float, default=None, help="User-measured room width in feet."
    )
    parser.add_argument(
        "--length-ft", type=float, default=None, help="User-measured room length in feet."
    )
    parser.add_argument(
        "--height-ft", type=float, default=None, help="User-measured room height in feet."
    )
    parser.add_argument(
        "--width-m",
        type=float,
        default=None,
        help="User-measured room width in meters (legacy manual option).",
    )
    parser.add_argument(
        "--length-m",
        type=float,
        default=None,
        help="User-measured room length in meters (legacy manual option).",
    )
    parser.add_argument(
        "--height-m",
        type=float,
        default=None,
        help="User-measured room height in meters (legacy manual option).",
    )
    args = parser.parse_args()

    ref_args = [
        args.ref_frame,
        args.ref_point_a,
        args.ref_point_b,
        args.ref_length_ft,
    ]
    if any(value is not None for value in ref_args) and not all(
        value is not None for value in ref_args
    ):
        parser.error(
            "Provide all of --ref-frame, --ref-point-a, --ref-point-b, --ref-length-ft "
            "or none of them."
        )

    video_path = args.video.expanduser().resolve()
    room_id = args.room_id
    room_dir = PROJECT_ROOT / "storage" / "rooms" / room_id

    try:
        video_result = process_video(
            video_path,
            room_id,
            room_dir,
            frame_interval_s=1.0,      # sample one frame per second
            max_frame_width=1280,      # resize longest side, preserving aspect
            max_keyframes=50,
        )
    except VideoProcessingError as exc:
        print("Video processing failed:", exc.code.value, exc.message)
        return 1

    (room_dir / "video_processing_result.json").write_text(
        video_result.model_dump_json(indent=2)
    )

    print("Video:", video_result.video)
    print("Sample frames:", len(video_result.extracted_frames))
    print("Selected keyframes:", len(video_result.selected_frames))
    for warning in video_result.warnings:
        print("Video warning:", warning.code, "-", warning.message)

    visual_result = process_visual_assets(
        video_result,
        room_id,
        room_dir,
    )

    (room_dir / "visual_assets.json").write_text(
        visual_result.model_dump_json(indent=2)
    )

    print("Visual available:", visual_result.available)
    print("Panoramas:", [p.image.relative_path for p in visual_result.panoramas])
    print(
        "Wall candidates:",
        [
            (c.candidate_id, c.frame_id, c.image.relative_path)
            for c in visual_result.wall_candidates
        ],
    )
    for warning in visual_result.warnings:
        print("Vision warning:", warning.code, "-", warning.message)
    if visual_result.error:
        print("Vision error:", visual_result.error)

    # ---- Stage 2: sparse SfM (unscaled, CPU-only) ----
    print()
    print("Running CPU-only sparse SfM (approximate pinhole intrinsics)...")
    try:
        reconstruction = reconstruct_sparse_scene(
            video_result,
            room_id,
            room_dir,
            assumed_horizontal_fov_deg=args.fov_deg,
        )
    except (ValueError, TypeError, GeometryError) as exc:
        print("SfM input error:", exc)
        reconstruction = None

    if reconstruction is not None:
        (room_dir / "sparse_reconstruction.json").write_text(
            reconstruction.model_dump_json(indent=2)
        )
        print(
            "SfM available:",
            reconstruction.available,
            f"(registered_frames={reconstruction.metrics.registered_frames}, "
            f"points={reconstruction.metrics.point_count}, "
            f"mean_reproj_px={reconstruction.metrics.mean_reprojection_error_px})",
        )
        if reconstruction.registered_frame_ids:
            print("Registered frames:", ", ".join(reconstruction.registered_frame_ids))
        for warning in reconstruction.warnings:
            print("SfM warning:", warning.code, "-", warning.message)
        if reconstruction.error:
            print("SfM error:", reconstruction.error)

    # ---- Stage 3/4: reference scale calibration + room estimate ----
    frame_paths = {
        frame.frame_id: room_dir / frame.image.relative_path
        for frame in video_result.extracted_frames
    }
    reference: ReferenceCalibration | None = None
    if any(value is not None for value in ref_args):
        try:
            def parse_ref_point(text: str) -> PixelPoint:
                x_text, y_text = [part.strip() for part in text.split(",")]
                return PixelPoint(x_px=float(x_text), y_px=float(y_text))

            reference = ReferenceCalibration(
                frame_id=args.ref_frame,
                point_a=parse_ref_point(args.ref_point_a),
                point_b=parse_ref_point(args.ref_point_b),
                known_length_m=feet_to_meters(args.ref_length_ft),
                source=MeasurementSource.USER_MEASURED,
            )
        except (ValueError, TypeError, ValidationError) as exc:
            print("Invalid reference calibration arguments:", exc)
            return 1
    elif reconstruction is not None and reconstruction.available:
        try:
            reference = prompt_optional_reference(
                reconstruction.registered_frame_ids, frame_paths
            )
        except (ValueError, TypeError, ValidationError) as exc:
            print("Reference calibration input skipped/failed:", exc)
            reference = None

    if reconstruction is not None and reconstruction.available and reference is not None:
        try:
            estimate = estimate_room_dimensions(
                room_id,
                reconstruction,
                reference,
            )
        except (ValueError, TypeError, GeometryError) as exc:
            print("Room estimation input error:", exc)
            estimate = None
        if estimate is not None:
            (room_dir / "room_estimation.json").write_text(
                estimate.model_dump_json(indent=2)
            )
            if estimate.available:
                print_room_estimate(estimate)
            else:
                print()
                print("Room estimation unavailable:", estimate.error)
                for warning in estimate.warnings:
                    print("  Estimation warning:", warning.code, "-", warning.message)
                print("Falling back to manual dimension entry.")
    elif reconstruction is None or not reconstruction.available:
        print()
        print("Sparse reconstruction unavailable; skipping automatic estimate.")
        print("Falling back to manual dimension entry.")
    else:
        print()
        print("No reference measurement supplied; skipping automatic estimate.")
        print("Falling back to manual dimension entry.")

    # ---- Stage 5: user-confirmed dimensions (feet UI -> meters internally) ----
    print()
    print("Enter user-confirmed dimensions (feet are converted to meters internally).")
    try:
        width_m, width_source = resolve_manual_dimension(
            "width", args.width_m, args.width_ft
        )
        length_m, length_source = resolve_manual_dimension(
            "length", args.length_m, args.length_ft
        )
        height_m, height_source = resolve_manual_dimension(
            "height", args.height_m, args.height_ft
        )
    except ValueError as exc:
        print("Invalid dimensions:", exc)
        return 1

    calibration = CalibrationRequest(
        dimensions=RoomDimensions(
            width=DimensionMeasurement(value_m=width_m, source=width_source),
            length=DimensionMeasurement(value_m=length_m, source=length_source),
            height=DimensionMeasurement(value_m=height_m, source=height_source),
        ),
    )

    try:
        scene = generate_scene(
            room_id,
            calibration,
            room_dir,
            visual_assets=visual_result,
        )
    except GeometryError as exc:
        print("Geometry processing failed:", exc.code.value, exc.message)
        if exc.details:
            print("Details:", exc.details)
        return 1

    (room_dir / "room_scene.json").write_text(
        scene.model_dump_json(indent=2)
    )

    print()
    print("Room scene generated:")
    print(f"  Width:  {format_feet(scene.dimensions.width.value_m)} ({scene.dimensions.width.value_m:.3f} m) [{scene.dimensions.width.source.value}]")
    print(f"  Length: {format_feet(scene.dimensions.length.value_m)} ({scene.dimensions.length.value_m:.3f} m) [{scene.dimensions.length.source.value}]")
    print(f"  Height: {format_feet(scene.dimensions.height.value_m)} ({scene.dimensions.height.value_m:.3f} m) [{scene.dimensions.height.source.value}]")
    print("  GLB:", room_dir / scene.glb.relative_path)
    print("  GLB size bytes:", scene.glb_size_bytes)
    if scene.wall_textures:
        print(
            "  Applied textures:",
            {wall.value: ref.relative_path for wall, ref in scene.wall_textures.items()},
        )
    for warning in scene.warnings:
        print("Geometry warning:", warning.code, "-", warning.message)
    print("Scene JSON:", room_dir / "room_scene.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
