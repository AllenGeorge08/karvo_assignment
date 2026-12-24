"""Tests for reference-based sparse reconstruction scale calibration."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas import (  # noqa: E402
    CameraIntrinsics,
    CameraPose,
    ErrorCode,
    MeasurementSource,
    PixelPoint,
    PointObservation,
    ReconstructionPoint,
    ReferenceCalibration,
    SparseReconstructionMetrics,
    SparseReconstructionResult,
    WarningMessage,
)
from app.services.geometry_estimator import GeometryError  # noqa: E402
from app.services.reconstruction_calibration import (  # noqa: E402
    calibrate_reconstruction_scale,
)

FRAME_A = "frame_0001"
FRAME_B = "frame_0002"


def make_intrinsics(width: int = 640, height: int = 480) -> CameraIntrinsics:
    return CameraIntrinsics(
        width_px=width,
        height_px=height,
        fx_px=500.0,
        fy_px=500.0,
        cx_px=width / 2.0,
        cy_px=height / 2.0,
        assumed_horizontal_fov_deg=65.0,
        note="test intrinsics",
    )


def make_reference(
    *,
    frame_id: str = FRAME_A,
    point_a: tuple[float, float] = (102.0, 121.0),
    point_b: tuple[float, float] = (498.0, 118.0),
    known_length_m: float = 5.0,
) -> ReferenceCalibration:
    return ReferenceCalibration(
        frame_id=frame_id,
        point_a=PixelPoint(x_px=point_a[0], y_px=point_a[1]),
        point_b=PixelPoint(x_px=point_b[0], y_px=point_b[1]),
        known_length_m=known_length_m,
        source=MeasurementSource.USER_MEASURED,
        label="reference length",
    )


def make_reconstruction(
    *,
    available: bool = True,
    scale_calibrated: bool = False,
    points: list[ReconstructionPoint] | None = None,
    observations: list[PointObservation] | None = None,
    cameras: list[CameraPose] | None = None,
    registered_frame_ids: list[str] | None = None,
    intrinsics: CameraIntrinsics | None | object = "default",
    warnings: list[WarningMessage] | None = None,
) -> SparseReconstructionResult:
    if points is None:
        points = [
            ReconstructionPoint(point_id="p1", xyz=(1.0, 2.0, 3.0)),
            ReconstructionPoint(point_id="p2", xyz=(1.0, 2.0, 5.0)),
            ReconstructionPoint(point_id="p3", xyz=(-2.0, 0.5, 1.0)),
        ]
    if observations is None:
        observations = [
            PointObservation(
                frame_id=FRAME_A,
                point_id="p1",
                x_px=100.0,
                y_px=120.0,
                reprojection_error_px=0.4,
            ),
            PointObservation(
                frame_id=FRAME_A,
                point_id="p2",
                x_px=500.0,
                y_px=120.0,
                reprojection_error_px=0.7,
            ),
            PointObservation(
                frame_id=FRAME_A,
                point_id="p3",
                x_px=300.0,
                y_px=400.0,
                reprojection_error_px=None,
            ),
            PointObservation(
                frame_id=FRAME_B,
                point_id="p1",
                x_px=10.0,
                y_px=10.0,
                reprojection_error_px=0.1,
            ),
        ]
    if cameras is None:
        rotation_b = [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        cameras = [
            CameraPose(
                frame_id=FRAME_A,
                rotation=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                translation=(0.5, -1.0, 2.0),
                inlier_count=12,
            ),
            CameraPose(
                frame_id=FRAME_B,
                rotation=rotation_b,
                translation=(1.0, 0.0, -3.0),
                inlier_count=8,
            ),
        ]
    if registered_frame_ids is None:
        registered_frame_ids = [FRAME_A, FRAME_B]
    if intrinsics == "default":
        intrinsics = make_intrinsics()
    if warnings is None:
        warnings = [
            WarningMessage(
                code="SFM_FRAMES_NOT_REGISTERED",
                message="synthetic warning preserved",
                stage="vision",
            )
        ]
    return SparseReconstructionResult(
        room_id="room-calib",
        available=available,
        intrinsics=intrinsics,  # type: ignore[arg-type]
        registered_frame_ids=registered_frame_ids,
        cameras=cameras,
        points=points,
        observations=observations,
        metrics=SparseReconstructionMetrics(
            registered_frames=2,
            point_count=len(points),
            observation_count=len(observations),
            mean_reprojection_error_px=0.55,
            median_reprojection_error_px=0.5,
        ),
        scale_calibrated=scale_calibrated,
        warnings=warnings,
        error=None if available else "synthetic unavailable reconstruction",
    )


def test_exact_scale_recovery_preserves_geometry_and_input() -> None:
    reconstruction = make_reconstruction()
    reference = make_reference()
    original_snapshot = reconstruction.model_dump()

    scaled, record = calibrate_reconstruction_scale(
        reconstruction, reference, max_match_distance_px=25.0
    )

    # Model-space distance between (1,2,3) and (1,2,5) is exactly 2.
    assert record.unscaled_distance == pytest.approx(2.0, abs=1e-12)
    assert record.scale_factor == pytest.approx(2.5, abs=1e-12)
    assert record.matched_point_ids == ("p1", "p2")
    assert record.endpoint_match_errors_px[0] == pytest.approx(
        math.hypot(2.0, 1.0), abs=1e-12
    )
    assert record.endpoint_match_errors_px[1] == pytest.approx(
        math.hypot(2.0, 2.0), abs=1e-12
    )
    assert record.reference == reference

    assert scaled is not reconstruction
    assert scaled.scale_calibrated is True
    assert scaled.available is True
    assert scaled.room_id == reconstruction.room_id
    assert scaled.error is None

    expected_xyz = {
        "p1": (2.5, 5.0, 7.5),
        "p2": (2.5, 5.0, 12.5),
        "p3": (-5.0, 1.25, 2.5),
    }
    for point in scaled.points:
        assert point.xyz == pytest.approx(expected_xyz[point.point_id], abs=1e-12)

    # Translations scale; rotations, intrinsics, observations, metrics and
    # warnings are preserved.
    assert scaled.cameras[0].translation == pytest.approx((1.25, -2.5, 5.0))
    assert scaled.cameras[1].translation == pytest.approx((2.5, 0.0, -7.5))
    for original_camera, scaled_camera in zip(reconstruction.cameras, scaled.cameras):
        assert scaled_camera.frame_id == original_camera.frame_id
        assert scaled_camera.rotation == original_camera.rotation
        assert scaled_camera.inlier_count == original_camera.inlier_count
    assert scaled.intrinsics == reconstruction.intrinsics
    assert scaled.observations == reconstruction.observations
    assert scaled.metrics == reconstruction.metrics
    assert scaled.warnings == reconstruction.warnings
    assert scaled.registered_frame_ids == reconstruction.registered_frame_ids

    # Input is untouched.
    assert reconstruction.model_dump() == original_snapshot
    assert reconstruction.scale_calibrated is False
    assert reconstruction.points[1].xyz == (1.0, 2.0, 5.0)
    assert reconstruction.cameras[0].translation == (0.5, -1.0, 2.0)


def test_reference_matching_ignores_observations_in_other_frames() -> None:
    # A closer observation in another frame must not be used.
    observations = [
        PointObservation(frame_id=FRAME_A, point_id="p1", x_px=100.0, y_px=120.0),
        PointObservation(frame_id=FRAME_A, point_id="p2", x_px=500.0, y_px=120.0),
        PointObservation(frame_id=FRAME_B, point_id="p3", x_px=102.0, y_px=121.0),
        PointObservation(frame_id=FRAME_B, point_id="p3", x_px=498.0, y_px=118.0),
    ]
    reconstruction = make_reconstruction(observations=observations)
    reference = make_reference()

    scaled, record = calibrate_reconstruction_scale(reconstruction, reference)
    assert record.matched_point_ids == ("p1", "p2")
    assert scaled.scale_calibrated is True


@pytest.mark.parametrize(
    ("mutate", "expected_code"),
    [
        (
            lambda r, ref: (r.model_copy(update={"available": False}), ref),
            ErrorCode.CALIBRATION_REQUIRED,
        ),
        (
            lambda r, ref: (r.model_copy(update={"scale_calibrated": True}), ref),
            ErrorCode.INVALID_STATE,
        ),
        (
            lambda r, ref: (
                r,
                make_reference(frame_id="missing_frame"),
            ),
            ErrorCode.CALIBRATION_REQUIRED,
        ),
        (
            lambda r, ref: (
                r.model_copy(update={"intrinsics": None}),
                ref,
            ),
            ErrorCode.CALIBRATION_REQUIRED,
        ),
        (
            lambda r, ref: (
                r,
                make_reference(point_a=(640.5, 120.0)),
            ),
            ErrorCode.VALIDATION_ERROR,
        ),
        (
            lambda r, ref: (
                r,
                make_reference(point_b=(300.0, 480.5)),
            ),
            ErrorCode.VALIDATION_ERROR,
        ),
        (
            lambda r, ref: (
                r,
                make_reference(point_b=(630.0, 460.0)),
            ),
            ErrorCode.CALIBRATION_REQUIRED,
        ),
        (
            lambda r, ref: (
                r,
                make_reference(point_a=(101.0, 120.0), point_b=(104.0, 122.0)),
            ),
            ErrorCode.CALIBRATION_REQUIRED,
        ),
    ],
)
def test_calibration_failures_do_not_fabricate_scale(
    mutate, expected_code: ErrorCode
) -> None:
    reconstruction = make_reconstruction()
    reference = make_reference()
    bad_reconstruction, bad_reference = mutate(reconstruction, reference)
    original_snapshot = bad_reconstruction.model_dump()

    with pytest.raises(GeometryError) as excinfo:
        calibrate_reconstruction_scale(bad_reconstruction, bad_reference)

    assert excinfo.value.code is expected_code
    assert excinfo.value.message
    assert bad_reconstruction.model_dump() == original_snapshot


def test_calibration_failure_when_endpoints_share_one_nearest_point() -> None:
    reference = make_reference(
        point_a=(101.0, 120.0), point_b=(104.0, 122.0), known_length_m=4.0
    )
    reconstruction = make_reconstruction()
    with pytest.raises(GeometryError) as excinfo:
        calibrate_reconstruction_scale(reconstruction, reference)
    assert excinfo.value.code is ErrorCode.CALIBRATION_REQUIRED
    assert "same reconstructed point" in excinfo.value.message
    assert excinfo.value.details == {"point_id": "p1"}


def test_calibration_failure_for_degenerate_model_distance() -> None:
    points = [
        ReconstructionPoint(point_id="p1", xyz=(1.0, 2.0, 3.0)),
        ReconstructionPoint(point_id="p2", xyz=(1.0, 2.0, 3.0)),
    ]
    observations = [
        PointObservation(frame_id=FRAME_A, point_id="p1", x_px=100.0, y_px=120.0),
        PointObservation(frame_id=FRAME_A, point_id="p2", x_px=500.0, y_px=120.0),
    ]
    reconstruction = make_reconstruction(
        points=points,
        observations=observations,
        registered_frame_ids=[FRAME_A],
        cameras=[make_reconstruction().cameras[0]],
    )
    with pytest.raises(GeometryError) as excinfo:
        calibrate_reconstruction_scale(reconstruction, make_reference())
    assert excinfo.value.code is ErrorCode.CALIBRATION_REQUIRED
    assert "coincident or too close" in excinfo.value.message


def test_calibration_failure_without_observations_in_reference_frame() -> None:
    observations = [
        PointObservation(frame_id=FRAME_B, point_id="p1", x_px=100.0, y_px=120.0),
        PointObservation(frame_id=FRAME_B, point_id="p2", x_px=500.0, y_px=120.0),
    ]
    reconstruction = make_reconstruction(observations=observations)
    with pytest.raises(GeometryError) as excinfo:
        calibrate_reconstruction_scale(reconstruction, make_reference())
    assert excinfo.value.code is ErrorCode.CALIBRATION_REQUIRED
    assert "No reconstructed point observations" in excinfo.value.message


@pytest.mark.parametrize("bad_threshold", [0.0, -1.0, float("nan"), float("inf"), True, "25"])
def test_invalid_match_threshold_raises(bad_threshold) -> None:
    with pytest.raises(GeometryError) as excinfo:
        calibrate_reconstruction_scale(
            make_reconstruction(),
            make_reference(),
            max_match_distance_px=bad_threshold,  # type: ignore[arg-type]
        )
    assert excinfo.value.code is ErrorCode.VALIDATION_ERROR
    assert "max_match_distance_px" in excinfo.value.message


def test_invalid_model_types_raise_validation_error() -> None:
    with pytest.raises(GeometryError) as excinfo:
        calibrate_reconstruction_scale("not-a-reconstruction", make_reference())  # type: ignore[arg-type]
    assert excinfo.value.code is ErrorCode.VALIDATION_ERROR

    with pytest.raises(GeometryError) as excinfo:
        calibrate_reconstruction_scale(make_reconstruction(), "not-a-reference")  # type: ignore[arg-type]
    assert excinfo.value.code is ErrorCode.VALIDATION_ERROR
