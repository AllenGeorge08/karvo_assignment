"""Tests for shared reconstruction contracts and unit conversions."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas import (  # noqa: E402
    CameraIntrinsics,
    CameraPose,
    DimensionEstimate,
    EstimatedRoomDimensions,
    MeasurementSource,
    PixelPoint,
    PlaneEstimate,
    PointObservation,
    ReconstructionPoint,
    ReferenceCalibration,
    RoomEstimationResult,
    ScaleCalibrationRecord,
    SparseReconstructionMetrics,
    SparseReconstructionResult,
    SparseReconstructionSummary,
    StageName,
    ErrorCode,
)
from app.units import (  # noqa: E402
    FEET_PER_METER,
    METERS_PER_FOOT,
    feet_to_meters,
    format_feet,
    meters_to_feet,
)


def make_reference() -> ReferenceCalibration:
    return ReferenceCalibration(
        frame_id="frame_0001",
        point_a=PixelPoint(x_px=100, y_px=120),
        point_b=PixelPoint(x_px=500, y_px=120),
        known_length_m=3.048,
        source=MeasurementSource.USER_MEASURED,
        label="door width",
    )


def make_estimate() -> RoomEstimationResult:
    dims = EstimatedRoomDimensions(
        width=DimensionEstimate(
            value_m=3.0, uncertainty_m=0.15, note="synthetic"
        ),
        length=DimensionEstimate(value_m=5.0, uncertainty_m=0.25),
        height=DimensionEstimate(value_m=2.5, uncertainty_m=0.10),
    )
    metrics = SparseReconstructionMetrics(
        registered_frames=4,
        point_count=10,
        observation_count=20,
        mean_reprojection_error_px=1.2,
        median_reprojection_error_px=0.8,
    )
    recon = SparseReconstructionResult(
        room_id="room-1",
        available=True,
        intrinsics=CameraIntrinsics(
            width_px=1920,
            height_px=1080,
            fx_px=1000,
            fy_px=1000,
            cx_px=960,
            cy_px=540,
            assumed_horizontal_fov_deg=65,
            note="assumed pinhole",
        ),
        registered_frame_ids=["frame_0001"],
        cameras=[
            CameraPose(
                frame_id="frame_0001",
                rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                translation=(0, 0, 0),
                inlier_count=20,
            )
        ],
        points=[ReconstructionPoint(point_id="p1", xyz=(0.0, 0.0, 1.0))],
        observations=[
            PointObservation(
                frame_id="frame_0001",
                point_id="p1",
                x_px=100,
                y_px=120,
                reprojection_error_px=0.5,
            )
        ],
        metrics=metrics,
    )
    assert recon.available
    return RoomEstimationResult(
        room_id="room-1",
        available=True,
        dimensions=dims,
        scale_calibration=ScaleCalibrationRecord(
            reference=make_reference(),
            scale_factor=2.0,
            unscaled_distance=1.524,
            matched_point_ids=("p1", "p2"),
            endpoint_match_errors_px=(0.4, 0.6),
        ),
        planes=[
            PlaneEstimate(
                normal=(0.0, 1.0, 0.0),
                offset=0.0,
                inlier_count=12,
                rms_residual_m=0.01,
                role="floor",
            )
        ],
        points_total=100,
        points_used=60,
    )


def test_exact_feet_meter_conversions() -> None:
    assert METERS_PER_FOOT == pytest.approx(0.3048)
    assert FEET_PER_METER == pytest.approx(1.0 / 0.3048)
    assert feet_to_meters(10.0) == pytest.approx(3.048)
    assert meters_to_feet(3.048) == pytest.approx(10.0)
    assert format_feet(2.5, decimals=1) == "8.2 ft"
    assert feet_to_meters(meters_to_feet(4.2)) == pytest.approx(4.2)

    for bad in (0, -1, float("nan"), float("inf"), True, "2"):
        with pytest.raises(ValueError):
            feet_to_meters(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            meters_to_feet(bad)  # type: ignore[arg-type]


def test_reference_calibration_validation() -> None:
    ref = make_reference()
    assert ref.known_length_m == pytest.approx(3.048)
    assert ref.source is MeasurementSource.USER_MEASURED

    with pytest.raises(ValidationError):
        ReferenceCalibration(
            frame_id="frame_0001",
            point_a=PixelPoint(x_px=100, y_px=120),
            point_b=PixelPoint(x_px=100, y_px=120),
            known_length_m=1.0,
            source=MeasurementSource.USER_MEASURED,
        )
    with pytest.raises(ValidationError):
        ReferenceCalibration(
            frame_id="frame_0001",
            point_a=PixelPoint(x_px=100, y_px=120),
            point_b=PixelPoint(x_px=200, y_px=120),
            known_length_m=1.0,
            source=MeasurementSource.VISION_ESTIMATED,
        )
    with pytest.raises(ValidationError):
        ReferenceCalibration(
            frame_id="frame_0001",
            point_a=PixelPoint(x_px=100, y_px=120),
            point_b=PixelPoint(x_px=200, y_px=120),
            known_length_m=0.0,
            source=MeasurementSource.USER_MEASURED,
        )


def test_dimension_estimate_invariants() -> None:
    estimate = DimensionEstimate(value_m=3.2, uncertainty_m=0.2)
    assert estimate.source is MeasurementSource.VISION_ESTIMATED
    assert estimate.verified is False

    with pytest.raises(ValidationError):
        DimensionEstimate(value_m=3.2, uncertainty_m=-0.1)
    with pytest.raises(ValidationError):
        DimensionEstimate(
            value_m=3.2,
            uncertainty_m=0.1,
            source=MeasurementSource.USER_MEASURED,
        )
    with pytest.raises(ValidationError):
        DimensionEstimate(value_m=3.2, uncertainty_m=0.1, verified=True)


def test_sparse_reconstruction_contract() -> None:
    result = SparseReconstructionResult(
        room_id="room-1",
        available=False,
        metrics=SparseReconstructionMetrics(
            registered_frames=0, point_count=0, observation_count=0
        ),
        error="Insufficient overlap",
    )
    assert result.scale_calibrated is False
    assert result.error == "Insufficient overlap"

    with pytest.raises(ValidationError):
        CameraPose(
            frame_id="f1",
            rotation=[[1, 0], [0, 1]],
            translation=(0, 0, 0),
        )
    with pytest.raises(ValidationError):
        CameraPose(
            frame_id="f1",
            rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            translation=(0, float("nan"), 0),
        )
    with pytest.raises(ValidationError):
        PointObservation(
            frame_id="f1", point_id="p1", x_px=-1, y_px=0, reprojection_error_px=0
        )


def test_sparse_reconstruction_summary_and_pipeline_enums() -> None:
    full = SparseReconstructionResult(
        room_id="room-1",
        available=True,
        intrinsics=CameraIntrinsics(
            width_px=640,
            height_px=480,
            fx_px=500,
            fy_px=500,
            cx_px=320,
            cy_px=240,
            assumed_horizontal_fov_deg=65,
        ),
        registered_frame_ids=["f1", "f2"],
        cameras=[],
        points=[],
        observations=[],
        metrics=SparseReconstructionMetrics(
            registered_frames=2,
            point_count=0,
            observation_count=0,
            mean_reprojection_error_px=0.5,
            median_reprojection_error_px=0.4,
        ),
        scale_calibrated=False,
    )
    summary = SparseReconstructionSummary.from_result(full)
    assert summary.room_id == "room-1"
    assert summary.available is True
    assert summary.registered_frame_ids == ["f1", "f2"]
    assert summary.metrics.registered_frames == 2
    assert summary.scale_calibrated is False
    with pytest.raises(TypeError):
        SparseReconstructionSummary.from_result({"room_id": "room-1"})  # type: ignore[arg-type]
    assert StageName.RECONSTRUCTION.value == "reconstruction"
    assert StageName.ESTIMATION.value == "estimation"
    assert ErrorCode.REFERENCE_CALIBRATION_FAILED.value == "REFERENCE_CALIBRATION_FAILED"
    assert ErrorCode.ROOM_ESTIMATION_FAILED.value == "ROOM_ESTIMATION_FAILED"


def test_room_estimation_contract_and_roundtrip() -> None:
    estimate = make_estimate()
    assert estimate.available and estimate.dimensions is not None
    assert estimate.dimensions.width.source is MeasurementSource.VISION_ESTIMATED
    assert estimate.scale_calibration is not None
    assert estimate.scale_calibration.scale_factor == pytest.approx(2.0)

    payload = estimate.model_dump_json()
    restored = RoomEstimationResult.model_validate_json(payload)
    assert restored == estimate

    unavailable = RoomEstimationResult(
        room_id="room-1",
        available=False,
        error="No unambiguous room planes",
    )
    assert unavailable.dimensions is None and unavailable.error is not None

    with pytest.raises(ValidationError):
        RoomEstimationResult(room_id="room-1", available=True, dimensions=None)
    with pytest.raises(ValidationError):
        RoomEstimationResult(
            room_id="room-1",
            available=False,
            dimensions=make_estimate().dimensions,
            error="should not include dimensions",
        )
    with pytest.raises(ValidationError):
        RoomEstimationResult(
            room_id="room-1",
            available=True,
            dimensions=make_estimate().dimensions,
            error="should not be set",
        )
    assert math.isclose(estimate.dimensions.width.uncertainty_m, 0.15)
