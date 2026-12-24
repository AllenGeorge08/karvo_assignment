"""Synthetic tests for sparse-plane rectangular room dimension estimation."""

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
    MeasurementSource,
    PixelPoint,
    PointObservation,
    ReconstructionPoint,
    ReferenceCalibration,
    RoomEstimationResult,
    SparseReconstructionMetrics,
    SparseReconstructionResult,
)
from app.services.room_estimation import estimate_room_dimensions  # noqa: E402

FRAME_REF = "frame_0001"
FRAME_OTHER = "frame_0002"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
ENDPOINT_OBS_A = (220.0, 340.0)
ENDPOINT_OBS_B = (900.0, 180.0)


def _intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        width_px=FRAME_WIDTH,
        height_px=FRAME_HEIGHT,
        fx_px=900.0,
        fy_px=900.0,
        cx_px=FRAME_WIDTH / 2.0,
        cy_px=FRAME_HEIGHT / 2.0,
        assumed_horizontal_fov_deg=65.0,
        note="synthetic pinhole intrinsics",
    )


def _identity_rotation() -> list[list[float]]:
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _rot_z(degrees: float) -> list[list[float]]:
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _default_cameras() -> list[CameraPose]:
    return [
        CameraPose(
            frame_id=FRAME_REF,
            rotation=_identity_rotation(),
            translation=(0.0, 0.0, 0.0),
            inlier_count=100,
        ),
        CameraPose(
            frame_id=FRAME_OTHER,
            rotation=_identity_rotation(),
            translation=(0.2, 0.0, 0.1),
            inlier_count=80,
        ),
    ]


def _plane_patch(
    *,
    center: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    normal: np.ndarray,
    count: int,
    rng: np.random.Generator,
    noise_m: float,
) -> np.ndarray:
    a = rng.uniform(-0.5, 0.5, size=(count, 1))
    b = rng.uniform(-0.5, 0.5, size=(count, 1))
    points = center + a * u_axis + b * v_axis
    if noise_m > 0.0:
        points = points + rng.normal(0.0, noise_m, size=count)[:, None] * normal
    return points


def _room_plane_patches(
    *,
    width: float,
    length: float,
    height: float,
    points_per_plane: int,
    noise_m: float,
    rng: np.random.Generator,
    include_planes: tuple[str, ...],
    skew_z_walls_deg: float = 0.0,
) -> list[np.ndarray]:
    center = np.array([width / 2.0, height / 2.0, length / 2.0], dtype=np.float64)
    x_axis = np.array([width, 0.0, 0.0], dtype=np.float64)
    y_axis = np.array([0.0, height, 0.0], dtype=np.float64)
    z_axis = np.array([0.0, 0.0, length], dtype=np.float64)

    skew = math.radians(skew_z_walls_deg)
    skew_normal = np.array([math.sin(skew), 0.0, math.cos(skew)], dtype=np.float64)
    skew_u = np.array([math.cos(skew) * width, 0.0, -math.sin(skew) * width])

    specs = {
        "floor": (
            center - np.array([0.0, height / 2.0, 0.0]),
            x_axis,
            z_axis,
            np.array([0.0, 1.0, 0.0]),
        ),
        "ceiling": (
            center + np.array([0.0, height / 2.0, 0.0]),
            x_axis,
            z_axis,
            np.array([0.0, 1.0, 0.0]),
        ),
        "xmin": (
            center - np.array([width / 2.0, 0.0, 0.0]),
            y_axis,
            z_axis,
            np.array([1.0, 0.0, 0.0]),
        ),
        "xmax": (
            center + np.array([width / 2.0, 0.0, 0.0]),
            y_axis,
            z_axis,
            np.array([1.0, 0.0, 0.0]),
        ),
        "zmin": (
            center - skew_normal * (length / 2.0),
            skew_u,
            y_axis,
            skew_normal,
        ),
        "zmax": (
            center + skew_normal * (length / 2.0),
            skew_u,
            y_axis,
            skew_normal,
        ),
    }
    patches: list[np.ndarray] = []
    for name in include_planes:
        plane_center, u_axis, v_axis, normal = specs[name]
        patches.append(
            _plane_patch(
                center=plane_center,
                u_axis=u_axis,
                v_axis=v_axis,
                normal=normal,
                count=points_per_plane,
                rng=rng,
                noise_m=noise_m,
            )
        )
    return patches


def make_room_reconstruction(
    *,
    width: float = 3.0,
    length: float = 5.0,
    height: float = 2.5,
    model_scale: float = 0.37,
    noise_m: float = 0.008,
    points_per_plane: int = 100,
    outlier_count: int = 15,
    include_planes: tuple[str, ...] = (
        "floor",
        "ceiling",
        "xmin",
        "xmax",
        "zmin",
        "zmax",
    ),
    skew_z_walls_deg: float = 0.0,
    seed: int = 11,
    cameras: list[CameraPose] | None = None,
    frame_id: str = FRAME_REF,
) -> tuple[SparseReconstructionResult, ReferenceCalibration]:
    rng = np.random.default_rng(seed)
    patches = _room_plane_patches(
        width=width,
        length=length,
        height=height,
        points_per_plane=points_per_plane,
        noise_m=noise_m,
        rng=rng,
        include_planes=include_planes,
        skew_z_walls_deg=skew_z_walls_deg,
    )
    meter_cloud = (
        np.vstack(patches)
        if patches
        else np.zeros((0, 3), dtype=np.float64)
    )

    # Exact reference endpoints on the floor plane (meters).
    endpoint_a_m = np.array([0.15 * width, 0.0, 0.20 * length], dtype=np.float64)
    endpoint_b_m = np.array([0.80 * width, 0.0, 0.75 * length], dtype=np.float64)
    known_length_m = float(np.linalg.norm(endpoint_b_m - endpoint_a_m))

    if outlier_count > 0:
        low = np.array([-1.0, -1.0, -1.0])
        high = np.array([width + 1.0, height + 1.0, length + 1.0])
        outliers = rng.uniform(low, high, size=(outlier_count, 3))
        meter_cloud = np.vstack([meter_cloud, outliers])

    meter_points_all = np.vstack([meter_cloud, endpoint_a_m, endpoint_b_m])
    model_points = (meter_points_all * model_scale).astype(np.float64)

    points: list[ReconstructionPoint] = []
    observations: list[PointObservation] = []
    for index, xyz in enumerate(model_points, start=1):
        point_id = f"p{index:06d}"
        points.append(
            ReconstructionPoint(
                point_id=point_id,
                xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
            )
        )
    endpoint_a_id = f"p{len(model_points) - 1:06d}"
    endpoint_b_id = f"p{len(model_points):06d}"
    observations.append(
        PointObservation(
            frame_id=frame_id,
            point_id=endpoint_a_id,
            x_px=ENDPOINT_OBS_A[0],
            y_px=ENDPOINT_OBS_A[1],
            reprojection_error_px=0.5,
        )
    )
    observations.append(
        PointObservation(
            frame_id=frame_id,
            point_id=endpoint_b_id,
            x_px=ENDPOINT_OBS_B[0],
            y_px=ENDPOINT_OBS_B[1],
            reprojection_error_px=0.6,
        )
    )

    reference = ReferenceCalibration(
        frame_id=frame_id,
        point_a=PixelPoint(
            x_px=ENDPOINT_OBS_A[0] + 1.5, y_px=ENDPOINT_OBS_A[1] - 0.75
        ),
        point_b=PixelPoint(
            x_px=ENDPOINT_OBS_B[0] - 1.0, y_px=ENDPOINT_OBS_B[1] + 0.5
        ),
        known_length_m=known_length_m,
        source=MeasurementSource.USER_MEASURED,
        label="synthetic floor reference",
    )

    camera_poses = cameras if cameras is not None else _default_cameras()
    if cameras is not None:
        frame_ids = [camera.frame_id for camera in camera_poses]
        if frame_id not in frame_ids:
            registered = [frame_id, *frame_ids]
        else:
            registered = frame_ids
    else:
        registered = [FRAME_REF, FRAME_OTHER]

    reconstruction = SparseReconstructionResult(
        room_id="room-synthetic",
        available=True,
        intrinsics=_intrinsics(),
        registered_frame_ids=list(dict.fromkeys(registered)),
        cameras=camera_poses,
        points=points,
        observations=observations,
        metrics=SparseReconstructionMetrics(
            registered_frames=len(camera_poses),
            point_count=len(points),
            observation_count=len(observations),
            mean_reprojection_error_px=0.55,
            median_reprojection_error_px=0.5,
        ),
        scale_calibrated=False,
        warnings=[],
        error=None,
    )
    return reconstruction, reference


def test_synthetic_room_estimation_recovers_dimensions_with_provenance() -> None:
    reconstruction, reference = make_room_reconstruction()
    result = estimate_room_dimensions("room-estimate", reconstruction, reference)

    assert result.room_id == "room-estimate"
    assert result.available is True
    assert result.error is None
    assert result.dimensions is not None
    assert result.scale_calibration is not None
    assert result.scale_calibration.scale_factor == pytest.approx(
        1.0 / 0.37, rel=1e-9
    )
    assert result.scale_calibration.matched_point_ids == tuple(
        result.scale_calibration.matched_point_ids
    )
    assert result.scale_calibration.endpoint_match_errors_px == pytest.approx(
        (math.hypot(1.5, 0.75), math.hypot(1.0, 0.5))
    )

    dims = result.dimensions
    assert dims.width.value_m == pytest.approx(3.0, abs=0.08)
    assert dims.length.value_m == pytest.approx(5.0, abs=0.08)
    assert dims.height.value_m == pytest.approx(2.5, abs=0.08)
    assert dims.width.value_m < dims.length.value_m

    for measurement in (dims.width, dims.length, dims.height):
        assert measurement.source is MeasurementSource.VISION_ESTIMATED
        assert measurement.verified is False
        assert math.isfinite(measurement.uncertainty_m)
        assert measurement.uncertainty_m >= 0.0
        assert measurement.note

    assert len(result.planes) >= 6
    roles = {plane.role for plane in result.planes if plane.role is not None}
    assert roles == {"vertical", "width", "length"}
    for plane in result.planes:
        norm = math.sqrt(sum(component * component for component in plane.normal))
        assert norm == pytest.approx(1.0, abs=1e-6)
        assert plane.inlier_count >= 12
        assert math.isfinite(plane.rms_residual_m)
        assert plane.rms_residual_m >= 0.0

    assert result.points_total == len(reconstruction.points)
    assert 0 < result.points_used <= result.points_total
    assert result.warnings
    assert any(warning.code == "ROOM_AXIS_HEURISTIC" for warning in result.warnings)

    # Pydantic roundtrip preserves every field.
    restored = RoomEstimationResult.model_validate_json(result.model_dump_json())
    assert restored == result


def test_uncertainty_reflects_plane_noise() -> None:
    quiet_reconstruction, quiet_reference = make_room_reconstruction(
        noise_m=0.004, seed=23
    )
    noisy_reconstruction, noisy_reference = make_room_reconstruction(
        noise_m=0.02, seed=23
    )
    quiet = estimate_room_dimensions(
        "room-quiet",
        quiet_reconstruction,
        quiet_reference,
        plane_distance_threshold_m=0.09,
    )
    noisy = estimate_room_dimensions(
        "room-noisy",
        noisy_reconstruction,
        noisy_reference,
        plane_distance_threshold_m=0.09,
    )

    assert quiet.available and noisy.available
    assert quiet.dimensions is not None and noisy.dimensions is not None

    def role_uncertainty(result: RoomEstimationResult, role: str) -> float:
        planes = [plane for plane in result.planes if plane.role == role]
        assert len(planes) == 2
        return math.hypot(
            planes[0].rms_residual_m, planes[1].rms_residual_m
        )

    for quiet_measure, noisy_measure, role in (
        (quiet.dimensions.width, noisy.dimensions.width, "width"),
        (quiet.dimensions.length, noisy.dimensions.length, "length"),
        (quiet.dimensions.height, noisy.dimensions.height, "vertical"),
    ):
        assert noisy_measure.uncertainty_m > quiet_measure.uncertainty_m
        assert math.isfinite(noisy_measure.uncertainty_m)
        assert noisy_measure.uncertainty_m >= 0.0
        assert noisy_measure.uncertainty_m == pytest.approx(
            role_uncertainty(noisy, role)
        )
        assert quiet_measure.uncertainty_m == pytest.approx(
            role_uncertainty(quiet, role)
        )


def test_reconstruction_unavailable_returns_unavailable_result() -> None:
    reconstruction, reference = make_room_reconstruction()
    unavailable = reconstruction.model_copy(
        update={"available": False, "error": "synthetic SfM failure"}
    )
    result = estimate_room_dimensions("room-unavailable", unavailable, reference)

    assert result.available is False
    assert result.dimensions is None
    assert result.scale_calibration is None
    assert result.error is not None and "synthetic SfM failure" in result.error
    assert result.warnings
    assert result.points_used == 0
    assert result.points_total == len(reconstruction.points)


def test_calibration_failure_returns_unavailable_result() -> None:
    reconstruction, reference = make_room_reconstruction()
    bad_reference = reference.model_copy(update={"frame_id": "missing_frame"})
    result = estimate_room_dimensions(
        "room-bad-reference", reconstruction, bad_reference
    )

    assert result.available is False
    assert result.dimensions is None
    assert result.scale_calibration is None
    assert result.error is not None
    assert "scale calibration failed" in result.error.lower()
    assert any(w.code == "SCALE_CALIBRATION_FAILED" for w in result.warnings)


def test_already_scaled_reconstruction_is_not_double_scaled() -> None:
    reconstruction, reference = make_room_reconstruction()
    already_scaled = reconstruction.model_copy(update={"scale_calibrated": True})
    result = estimate_room_dimensions(
        "room-already-scaled", already_scaled, reference
    )
    assert result.available is False
    assert result.dimensions is None
    assert result.error is not None and "already scale calibrated" in result.error


def test_too_few_points_returns_unavailable_without_fabricated_dimensions() -> None:
    points = [
        ReconstructionPoint(point_id="p1", xyz=(0.0, 0.0, 0.0)),
        ReconstructionPoint(point_id="p2", xyz=(2.0, 0.0, 0.0)),
    ]
    observations = [
        PointObservation(
            frame_id=FRAME_REF, point_id="p1", x_px=100.0, y_px=100.0
        ),
        PointObservation(
            frame_id=FRAME_REF, point_id="p2", x_px=300.0, y_px=100.0
        ),
    ]
    reference = ReferenceCalibration(
        frame_id=FRAME_REF,
        point_a=PixelPoint(x_px=100.0, y_px=100.0),
        point_b=PixelPoint(x_px=300.0, y_px=100.0),
        known_length_m=2.0,
        source=MeasurementSource.USER_MEASURED,
    )
    reconstruction = SparseReconstructionResult(
        room_id="room-tiny",
        available=True,
        intrinsics=_intrinsics(),
        registered_frame_ids=[FRAME_REF],
        cameras=[
            CameraPose(
                frame_id=FRAME_REF,
                rotation=_identity_rotation(),
                translation=(0.0, 0.0, 0.0),
            )
        ],
        points=points,
        observations=observations,
        metrics=SparseReconstructionMetrics(
            registered_frames=1, point_count=2, observation_count=2
        ),
    )

    result = estimate_room_dimensions("room-tiny", reconstruction, reference)
    assert result.available is False
    assert result.dimensions is None
    assert result.scale_calibration is not None
    assert result.error is not None and "Insufficient scaled 3D points" in result.error
    assert result.points_total == 2
    assert result.points_used == 0
    assert result.warnings


def test_collinear_points_return_unavailable() -> None:
    rng = np.random.default_rng(5)
    line = np.zeros((60, 3), dtype=np.float64)
    line[:, 0] = rng.uniform(0.0, 4.0, size=60)
    line[:, 1] = 1.0
    line[:, 2] = 2.0
    meter_points = np.vstack([line, [[0.5, 1.0, 2.0], [3.5, 1.0, 2.0]]])
    model_scale = 0.5
    model_points = meter_points * model_scale
    points = [
        ReconstructionPoint(
            point_id=f"p{index:06d}",
            xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
        )
        for index, xyz in enumerate(model_points, start=1)
    ]
    observations = [
        PointObservation(
            frame_id=FRAME_REF,
            point_id=f"p{len(points) - 1:06d}",
            x_px=200.0,
            y_px=200.0,
        ),
        PointObservation(
            frame_id=FRAME_REF,
            point_id=f"p{len(points):06d}",
            x_px=700.0,
            y_px=200.0,
        ),
    ]
    reference = ReferenceCalibration(
        frame_id=FRAME_REF,
        point_a=PixelPoint(x_px=200.0, y_px=200.0),
        point_b=PixelPoint(x_px=700.0, y_px=200.0),
        known_length_m=3.0,
        source=MeasurementSource.USER_MEASURED,
    )
    reconstruction = SparseReconstructionResult(
        room_id="room-line",
        available=True,
        intrinsics=_intrinsics(),
        registered_frame_ids=[FRAME_REF],
        cameras=[
            CameraPose(
                frame_id=FRAME_REF,
                rotation=_identity_rotation(),
                translation=(0.0, 0.0, 0.0),
            )
        ],
        points=points,
        observations=observations,
        metrics=SparseReconstructionMetrics(
            registered_frames=1,
            point_count=len(points),
            observation_count=len(observations),
        ),
    )
    result = estimate_room_dimensions("room-line", reconstruction, reference)
    assert result.available is False
    assert result.dimensions is None
    assert result.error is not None
    assert "planar evidence" in result.error.lower() or "plane" in result.error.lower()
    assert result.scale_calibration is not None


def test_single_plane_returns_unavailable() -> None:
    reconstruction, reference = make_room_reconstruction(
        include_planes=("floor",),
        outlier_count=0,
        seed=31,
    )
    result = estimate_room_dimensions("room-one-plane", reconstruction, reference)
    assert result.available is False
    assert result.dimensions is None
    assert result.error is not None
    assert "plane pair" in result.error.lower()
    assert result.scale_calibration is not None
    assert result.planes


def test_missing_opposing_wall_pair_returns_unavailable() -> None:
    reconstruction, reference = make_room_reconstruction(
        include_planes=("floor", "ceiling", "xmin", "xmax", "zmin"),
        seed=37,
    )
    result = estimate_room_dimensions(
        "room-missing-pair", reconstruction, reference
    )
    assert result.available is False
    assert result.dimensions is None
    assert result.error is not None
    assert "missing opposing plane pairs" in result.error.lower()
    assert result.scale_calibration is not None


def test_non_orthogonal_planes_return_unavailable() -> None:
    reconstruction, reference = make_room_reconstruction(
        skew_z_walls_deg=35.0,
        seed=41,
    )
    result = estimate_room_dimensions(
        "room-skewed", reconstruction, reference
    )
    assert result.available is False
    assert result.dimensions is None
    assert result.error is not None
    assert "orthogonal" in result.error.lower()
    assert result.scale_calibration is not None


def test_upright_heuristic_with_explicit_rolling_cameras() -> None:
    cameras = [
        CameraPose(
            frame_id=FRAME_REF,
            rotation=_rot_z(10.0),
            translation=(0.0, 0.0, 0.0),
        ),
        CameraPose(
            frame_id=FRAME_OTHER,
            rotation=_rot_z(-10.0),
            translation=(0.1, 0.0, 0.0),
        ),
    ]
    reconstruction, reference = make_room_reconstruction(cameras=cameras)
    result = estimate_room_dimensions("room-tilted-cam", reconstruction, reference)
    assert result.available is True
    assert result.dimensions is not None
    assert result.dimensions.height.value_m == pytest.approx(2.5, abs=0.08)
    assert result.dimensions.width.value_m == pytest.approx(3.0, abs=0.08)
    assert result.dimensions.length.value_m == pytest.approx(5.0, abs=0.08)


def test_inconsistent_upright_cameras_return_unavailable() -> None:
    cameras = [
        CameraPose(
            frame_id=f"frame_roll_{angle}",
            rotation=_rot_z(angle),
            translation=(0.0, 0.0, 0.0),
        )
        for angle in (0.0, 120.0, 240.0)
    ]
    reconstruction, reference = make_room_reconstruction(cameras=cameras)
    result = estimate_room_dimensions("room-no-upright", reconstruction, reference)
    assert result.available is False
    assert result.dimensions is None
    assert result.error is not None and "vertical axis" in result.error.lower()
    assert result.scale_calibration is not None


@pytest.mark.parametrize("bad_room_id", ["", "   ", "../escape", "a/b", "a..b"])
def test_invalid_room_id_raises_value_error(bad_room_id: str) -> None:
    reconstruction, reference = make_room_reconstruction()
    with pytest.raises(ValueError):
        estimate_room_dimensions(bad_room_id, reconstruction, reference)


def test_invalid_types_and_tuning_parameters_raise() -> None:
    reconstruction, reference = make_room_reconstruction()
    with pytest.raises(TypeError):
        estimate_room_dimensions("room", "not-a-reconstruction", reference)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        estimate_room_dimensions("room", reconstruction, "not-a-reference")  # type: ignore[arg-type]

    bad_kwargs = [
        {"max_match_distance_px": 0.0},
        {"plane_distance_threshold_m": -0.1},
        {"plane_distance_threshold_m": float("nan")},
        {"ransac_iterations": 0},
        {"ransac_iterations": True},
        {"min_plane_inliers": 2},
        {"max_planes": 5},
        {"plane_merge_angle_deg": 90.0},
        {"plane_merge_offset_m": -0.01},
        {"parallel_tolerance_deg": 0.0},
        {"orthogonality_tolerance_deg": 95.0},
        {"upright_tolerance_deg": 0.0},
        {"min_upright_consistency": 1.5},
        {"rng_seed": -1},
    ]
    for kwargs in bad_kwargs:
        with pytest.raises(ValueError):
            estimate_room_dimensions("room", reconstruction, reference, **kwargs)
