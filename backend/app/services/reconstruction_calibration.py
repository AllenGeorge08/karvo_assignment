"""Reference-based metric scale calibration for sparse reconstructions.

The SfM reconstruction is expressed in arbitrary units.  A single
user-supplied reference distance between two pixels in one registered frame is
matched to reconstructed 3D points to compute one exact scale factor.  No
scale is invented or extrapolated beyond that reference measurement.

Public entry point: :func:`calibrate_reconstruction_scale`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.schemas import (
    CameraPose,
    ErrorCode,
    ReconstructionPoint,
    ReferenceCalibration,
    ScaleCalibrationRecord,
    SparseReconstructionResult,
)

from .geometry_estimator import GeometryError

__all__ = ["calibrate_reconstruction_scale"]

_MIN_MODEL_DISTANCE = 1e-9


def _require_finite_positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            f"{name} must be a finite positive number",
            {"parameter": name, "value": repr(value)},
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            f"{name} must be a finite positive number",
            {"parameter": name, "value": repr(value)},
        )
    return number


def _validate_reference(
    reconstruction: SparseReconstructionResult,
    reference: ReferenceCalibration,
) -> None:
    if not isinstance(reconstruction, SparseReconstructionResult):
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            "reconstruction must be a SparseReconstructionResult",
            {"type": type(reconstruction).__name__},
        )
    if not isinstance(reference, ReferenceCalibration):
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            "reference must be a ReferenceCalibration",
            {"type": type(reference).__name__},
        )
    if not reconstruction.available:
        raise GeometryError(
            ErrorCode.CALIBRATION_REQUIRED,
            "Sparse reconstruction is unavailable; scale cannot be calibrated",
        )
    if reconstruction.scale_calibrated:
        raise GeometryError(
            ErrorCode.INVALID_STATE,
            "Sparse reconstruction is already scale calibrated; refusing to "
            "apply a second scale factor",
        )
    intrinsics = reconstruction.intrinsics
    if intrinsics is None:
        raise GeometryError(
            ErrorCode.CALIBRATION_REQUIRED,
            "Sparse reconstruction has no camera intrinsics; reference pixel "
            "coordinates cannot be validated",
        )

    frame_id = reference.frame_id
    if frame_id not in set(reconstruction.registered_frame_ids):
        raise GeometryError(
            ErrorCode.CALIBRATION_REQUIRED,
            f"Reference frame '{frame_id}' is not a registered frame in the "
            "sparse reconstruction",
            {"frame_id": frame_id},
        )

    for label, point in (("point_a", reference.point_a), ("point_b", reference.point_b)):
        x_px = float(point.x_px)
        y_px = float(point.y_px)
        if (
            not math.isfinite(x_px)
            or not math.isfinite(y_px)
            or x_px < 0.0
            or y_px < 0.0
            or x_px > float(intrinsics.width_px)
            or y_px > float(intrinsics.height_px)
        ):
            raise GeometryError(
                ErrorCode.VALIDATION_ERROR,
                f"Reference {label} ({x_px}, {y_px}) lies outside the "
                f"{intrinsics.width_px}x{intrinsics.height_px} frame bounds",
                {
                    "endpoint": label,
                    "x_px": x_px,
                    "y_px": y_px,
                    "width_px": intrinsics.width_px,
                    "height_px": intrinsics.height_px,
                },
            )

    known_length = float(reference.known_length_m)
    if not math.isfinite(known_length) or known_length <= 0.0:
        raise GeometryError(
            ErrorCode.INVALID_DIMENSIONS,
            "Reference known_length_m must be finite and positive",
            {"known_length_m": repr(reference.known_length_m)},
        )


def calibrate_reconstruction_scale(
    reconstruction: SparseReconstructionResult,
    reference: ReferenceCalibration,
    *,
    max_match_distance_px: float = 25.0,
) -> tuple[SparseReconstructionResult, ScaleCalibrationRecord]:
    """Scale an unscaled sparse reconstruction from one reference distance.

    Each reference endpoint pixel is matched to the nearest
    :class:`PointObservation` in ``reference.frame_id`` within
    ``max_match_distance_px``.  The two endpoints must match two distinct
    reconstructed points.  The returned reconstruction is a new copy with all
    point coordinates and camera translations multiplied by one scale factor;
    rotations, intrinsics, observations, metrics, frame IDs and warnings are
    preserved unchanged.  The input reconstruction is never mutated.

    Raises
    ------
    GeometryError
        With a shared :class:`ErrorCode` when the reconstruction/reference
        cannot produce a defensible scale factor.
    """

    if not isinstance(reconstruction, SparseReconstructionResult):
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            "reconstruction must be a SparseReconstructionResult",
            {"type": type(reconstruction).__name__},
        )
    if not isinstance(reference, ReferenceCalibration):
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            "reference must be a ReferenceCalibration",
            {"type": type(reference).__name__},
        )
    threshold_px = _require_finite_positive_float(
        "max_match_distance_px", max_match_distance_px
    )
    _validate_reference(reconstruction, reference)

    point_by_id: dict[str, np.ndarray] = {}
    for point in reconstruction.points:
        xyz = np.asarray(point.xyz, dtype=np.float64)
        if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
            raise GeometryError(
                ErrorCode.VALIDATION_ERROR,
                f"Reconstructed point '{point.point_id}' has invalid coordinates",
                {"point_id": point.point_id},
            )
        if point.point_id in point_by_id:
            raise GeometryError(
                ErrorCode.VALIDATION_ERROR,
                f"Duplicate reconstructed point_id '{point.point_id}'",
                {"point_id": point.point_id},
            )
        point_by_id[point.point_id] = xyz

    frame_id = reference.frame_id
    observations: list[tuple[str, float, float, np.ndarray]] = []
    for observation in reconstruction.observations:
        if observation.frame_id != frame_id:
            continue
        xyz = point_by_id.get(observation.point_id)
        if xyz is None:
            continue
        x_px = float(observation.x_px)
        y_px = float(observation.y_px)
        if not (math.isfinite(x_px) and math.isfinite(y_px)):
            continue
        observations.append((observation.point_id, x_px, y_px, xyz))
    if not observations:
        raise GeometryError(
            ErrorCode.CALIBRATION_REQUIRED,
            f"No reconstructed point observations are available in reference "
            f"frame '{frame_id}'",
            {"frame_id": frame_id},
        )

    def match_endpoint(
        label: str, x_px: float, y_px: float
    ) -> tuple[str, np.ndarray, float]:
        best_key: tuple[float, str] | None = None
        best: tuple[str, np.ndarray, float] | None = None
        for point_id, obs_x, obs_y, xyz in observations:
            error_px = math.hypot(x_px - obs_x, y_px - obs_y)
            if not math.isfinite(error_px) or error_px > threshold_px:
                continue
            key = (error_px, point_id)
            if best_key is None or key < best_key:
                best_key = key
                best = (point_id, xyz, error_px)
        if best is None:
            raise GeometryError(
                ErrorCode.CALIBRATION_REQUIRED,
                f"Reference {label} ({x_px}, {y_px}) did not match any "
                f"observation in frame '{frame_id}' within "
                f"{threshold_px} px",
                {
                    "endpoint": label,
                    "frame_id": frame_id,
                    "x_px": x_px,
                    "y_px": y_px,
                    "max_match_distance_px": threshold_px,
                },
            )
        return best

    match_a = match_endpoint(
        "point_a", float(reference.point_a.x_px), float(reference.point_a.y_px)
    )
    match_b = match_endpoint(
        "point_b", float(reference.point_b.x_px), float(reference.point_b.y_px)
    )
    point_a_id, xyz_a, error_a_px = match_a
    point_b_id, xyz_b, error_b_px = match_b
    if point_a_id == point_b_id:
        raise GeometryError(
            ErrorCode.CALIBRATION_REQUIRED,
            f"Reference endpoints both matched the same reconstructed point "
            f"'{point_a_id}'; two distinct endpoints are required",
            {"point_id": point_a_id},
        )

    unscaled_distance = float(np.linalg.norm(xyz_b - xyz_a))
    if not math.isfinite(unscaled_distance) or unscaled_distance <= _MIN_MODEL_DISTANCE:
        raise GeometryError(
            ErrorCode.CALIBRATION_REQUIRED,
            "Matched reconstructed points are coincident or too close to "
            "define a scale factor",
            {
                "matched_point_ids": [point_a_id, point_b_id],
                "unscaled_distance": unscaled_distance
                if math.isfinite(unscaled_distance)
                else None,
            },
        )

    scale_factor = float(reference.known_length_m) / unscaled_distance
    if not math.isfinite(scale_factor) or scale_factor <= 0.0:
        raise GeometryError(
            ErrorCode.INVALID_DIMENSIONS,
            "Computed scale factor is not finite and positive",
            {"scale_factor": scale_factor if math.isfinite(scale_factor) else None},
        )

    scaled_points: list[ReconstructionPoint] = []
    for point in reconstruction.points:
        scaled_xyz = tuple(float(value) * scale_factor for value in point.xyz)
        if not all(math.isfinite(value) for value in scaled_xyz):
            raise GeometryError(
                ErrorCode.INVALID_DIMENSIONS,
                "Scaling produced non-finite point coordinates",
                {"point_id": point.point_id},
            )
        scaled_points.append(
            ReconstructionPoint(point_id=point.point_id, xyz=scaled_xyz)
        )

    scaled_cameras: list[CameraPose] = []
    for camera in reconstruction.cameras:
        scaled_translation = tuple(
            float(value) * scale_factor for value in camera.translation
        )
        if not all(math.isfinite(value) for value in scaled_translation):
            raise GeometryError(
                ErrorCode.INVALID_DIMENSIONS,
                "Scaling produced non-finite camera translations",
                {"frame_id": camera.frame_id},
            )
        scaled_cameras.append(
            CameraPose(
                frame_id=camera.frame_id,
                rotation=[list(row) for row in camera.rotation],
                translation=scaled_translation,
                inlier_count=camera.inlier_count,
            )
        )

    record = ScaleCalibrationRecord(
        reference=reference.model_copy(deep=True),
        scale_factor=float(scale_factor),
        unscaled_distance=float(unscaled_distance),
        matched_point_ids=(point_a_id, point_b_id),
        endpoint_match_errors_px=(float(error_a_px), float(error_b_px)),
    )
    scaled_reconstruction = SparseReconstructionResult(
        room_id=reconstruction.room_id,
        available=reconstruction.available,
        intrinsics=(
            reconstruction.intrinsics.model_copy(deep=True)
            if reconstruction.intrinsics is not None
            else None
        ),
        registered_frame_ids=list(reconstruction.registered_frame_ids),
        cameras=scaled_cameras,
        points=scaled_points,
        observations=[
            observation.model_copy(deep=True)
            for observation in reconstruction.observations
        ],
        metrics=reconstruction.metrics.model_copy(deep=True),
        scale_calibrated=True,
        warnings=[
            warning.model_copy(deep=True) for warning in reconstruction.warnings
        ],
        error=reconstruction.error,
    )
    return scaled_reconstruction, record
