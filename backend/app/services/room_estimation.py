"""Sparse-plane detection and rectangular room dimension estimation.

Public entry point: :func:`estimate_room_dimensions`.

The estimation pipeline is deliberately conservative:

1. The unscaled sparse reconstruction is converted to meters with one
   reference measurement (:func:`calibrate_reconstruction_scale`).  No scale
   is inferred without that reference.
2. Planes are detected with deterministic, CPU-only NumPy RANSAC.  Tiny planes
   and near-duplicate planes are rejected; measured RMS residuals and inlier
   counts are preserved on every :class:`PlaneEstimate`.
3. Under the rectangular-room (Manhattan) assumption, exactly three mutually
   orthogonal plane-normal directions must each be supported by a pair of
   opposing parallel planes.  The vertical direction is selected with a
   documented upright-phone heuristic: the average of camera-derived world-up
   vectors ``-R^T [0, 1, 0]``.  Of the two horizontal extents, the smaller is
   reported as width and the larger as length.
4. Any insufficient or ambiguous evidence yields ``available=False`` with an
   explicit error; dimensions are never guessed.

Plane convention: a fitted plane satisfies ``normal . x = offset`` with a unit
normal whose largest-magnitude component is positive (deterministic sign).
Distances between parallel plane pairs are ``abs(offset_b - offset_a)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.schemas import (
    DimensionEstimate,
    ErrorCode,
    EstimatedRoomDimensions,
    PlaneEstimate,
    ReferenceCalibration,
    RoomEstimationResult,
    ScaleCalibrationRecord,
    SparseReconstructionResult,
    WarningMessage,
)

from .geometry_estimator import (
    GeometryError,
    validate_room_dimension_values,
)
from .reconstruction_calibration import calibrate_reconstruction_scale

__all__ = ["estimate_room_dimensions"]

_STAGE = "geometry"
_EPS = 1e-9


@dataclass(frozen=True)
class _DetectedPlane:
    normal: np.ndarray  # unit normal, sign canonicalised
    offset: float
    inlier_indices: np.ndarray
    inlier_count: int
    rms_residual_m: float


@dataclass(frozen=True)
class _DirectionCluster:
    plane_indices: tuple[int, ...]
    representative: np.ndarray  # unit normal of the direction


# ---------------------------------------------------------------------------
# Argument validation (programmer errors raise)
# ---------------------------------------------------------------------------
def _validate_room_id(room_id: Any) -> str:
    if not isinstance(room_id, str) or not room_id.strip():
        raise ValueError("room_id must be a non-empty string")
    if (
        "/" in room_id
        or "\\" in room_id
        or "\x00" in room_id
        or room_id in {".", ".."}
        or ".." in room_id
    ):
        raise ValueError("room_id must not contain path separators or traversal segments")
    return room_id


def _require_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _require_positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def _require_nonnegative_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return number


def _require_tolerance_deg(name: str, value: Any) -> float:
    number = _require_positive_float(name, value)
    if number >= 90.0:
        raise ValueError(f"{name} must be < 90 degrees")
    return number


# ---------------------------------------------------------------------------
# Plane fitting helpers
# ---------------------------------------------------------------------------
def _canonicalise_plane(normal: np.ndarray, offset: float) -> tuple[np.ndarray, float]:
    normal = np.asarray(normal, dtype=np.float64).reshape(3)
    axis = int(np.argmax(np.abs(normal)))
    if normal[axis] < 0.0:
        normal = -normal
        offset = -offset
    return normal, float(offset)


def _fit_plane_pca(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Least-squares plane through ``points`` via PCA/SVD.

    Returns ``(unit_normal, offset)`` or ``None`` when the points are too few
    or degenerate (e.g. collinear).
    """

    if points.shape[0] < 3 or not np.all(np.isfinite(points)):
        return None
    centroid = points.mean(axis=0)
    centred = points - centroid
    try:
        _, singular_values, vh = np.linalg.svd(centred, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if vh.shape != (3, 3) or not np.all(np.isfinite(vh)):
        return None
    # Second singular value measures in-plane spread; near-zero means collinear.
    if singular_values.shape[0] < 2 or singular_values[1] <= _EPS:
        return None
    normal = vh[-1].astype(np.float64)
    norm = float(np.linalg.norm(normal))
    if not math.isfinite(norm) or norm <= _EPS:
        return None
    normal = normal / norm
    offset = float(np.dot(normal, centroid))
    if not math.isfinite(offset):
        return None
    return _canonicalise_plane(normal, offset)


def _line_angle_deg(normal_a: np.ndarray, normal_b: np.ndarray) -> float:
    """Angle in [0, 90] degrees between unoriented plane-normal lines."""

    dot = float(np.clip(abs(float(np.dot(normal_a, normal_b))), 0.0, 1.0))
    return math.degrees(math.acos(dot))


def _detect_planes(
    points: np.ndarray,
    *,
    distance_threshold_m: float,
    ransac_iterations: int,
    min_inliers: int,
    max_planes: int,
    merge_angle_deg: float,
    merge_offset_m: float,
    rng: np.random.Generator,
) -> list[_DetectedPlane]:
    total = points.shape[0]
    remaining = np.ones(total, dtype=bool)
    accepted: list[_DetectedPlane] = []
    merge_angle_rad = math.radians(merge_angle_deg)

    while len(accepted) < max_planes:
        active = np.flatnonzero(remaining)
        if active.shape[0] < max(3, min_inliers):
            break
        active_points = points[active]
        active_count = active_points.shape[0]

        best_count = -1
        best_mask: np.ndarray | None = None
        best_normal: np.ndarray | None = None
        best_offset = 0.0
        best_residual_sum = math.inf

        for _ in range(ransac_iterations):
            sample = rng.choice(active_count, size=3, replace=False)
            p0 = active_points[int(sample[0])]
            p1 = active_points[int(sample[1])]
            p2 = active_points[int(sample[2])]
            normal = np.cross(p1 - p0, p2 - p0)
            norm = float(np.linalg.norm(normal))
            if not math.isfinite(norm) or norm <= _EPS:
                continue
            normal = normal / norm
            offset = float(np.dot(normal, p0))
            if not math.isfinite(offset):
                continue
            residuals = np.abs(active_points @ normal - offset)
            mask = residuals <= distance_threshold_m
            count = int(np.count_nonzero(mask))
            if count < min_inliers:
                continue
            if count > best_count:
                best_count = count
                best_mask = mask
                best_normal = normal
                best_offset = offset
                best_residual_sum = float(np.sum(residuals[mask]))
            elif count == best_count:
                residual_sum = float(np.sum(residuals[mask]))
                if residual_sum < best_residual_sum:
                    best_mask = mask
                    best_normal = normal
                    best_offset = offset
                    best_residual_sum = residual_sum

        if best_mask is None or best_normal is None:
            break

        inlier_global = active[best_mask]
        fit: tuple[np.ndarray, float] | None = None
        # Refine twice, re-collecting inliers against each refined plane.
        for _ in range(2):
            fit = _fit_plane_pca(points[inlier_global])
            if fit is None:
                break
            normal, offset = fit
            residuals = np.abs(active_points @ normal - offset)
            mask = residuals <= distance_threshold_m
            count = int(np.count_nonzero(mask))
            if count < min_inliers:
                fit = None
                break
            new_inliers = active[mask]
            if np.array_equal(new_inliers, inlier_global):
                inlier_global = new_inliers
                break
            inlier_global = new_inliers

        if fit is None:
            # Degenerate candidate: drop its points and keep searching.
            remaining[active[best_mask]] = False
            continue

        refit = _fit_plane_pca(points[inlier_global])
        if refit is None:
            remaining[inlier_global] = False
            continue
        normal, offset = refit
        residuals = np.abs(points[inlier_global] @ normal - offset)
        rms = float(np.sqrt(np.mean(residuals**2)))
        if not math.isfinite(rms):
            remaining[inlier_global] = False
            continue

        remaining[inlier_global] = False

        duplicate = False
        for plane in accepted:
            angle = math.acos(
                float(
                    np.clip(
                        abs(float(np.dot(plane.normal, normal))), 0.0, 1.0
                    )
                )
            )
            if (
                angle <= merge_angle_rad
                and abs(plane.offset - offset) <= merge_offset_m
            ):
                duplicate = True
                break
        if duplicate:
            continue

        accepted.append(
            _DetectedPlane(
                normal=normal,
                offset=offset,
                inlier_indices=inlier_global,
                inlier_count=int(inlier_global.shape[0]),
                rms_residual_m=rms,
            )
        )

    return accepted


# ---------------------------------------------------------------------------
# Direction clustering and upright heuristic
# ---------------------------------------------------------------------------
def _cluster_directions(
    planes: list[_DetectedPlane],
    *,
    parallel_tolerance_deg: float,
) -> list[_DirectionCluster]:
    clusters: list[list[int]] = []
    representatives: list[np.ndarray] = []

    order = sorted(
        range(len(planes)),
        key=lambda index: (-planes[index].inlier_count, index),
    )
    for index in order:
        normal = planes[index].normal
        assigned = False
        for cluster_index, cluster in enumerate(clusters):
            if (
                _line_angle_deg(normal, representatives[cluster_index])
                <= parallel_tolerance_deg
            ):
                cluster.append(index)
                base = planes[cluster[0]].normal
                aligned_sum = np.zeros(3, dtype=np.float64)
                for member in cluster:
                    member_normal = planes[member].normal
                    if float(np.dot(member_normal, base)) < 0.0:
                        member_normal = -member_normal
                    aligned_sum += member_normal
                norm = float(np.linalg.norm(aligned_sum))
                if math.isfinite(norm) and norm > _EPS:
                    representatives[cluster_index] = aligned_sum / norm
                assigned = True
                break
        if not assigned:
            clusters.append([index])
            representatives.append(normal.copy())

    return [
        _DirectionCluster(
            plane_indices=tuple(cluster),
            representative=representatives[index],
        )
        for index, cluster in enumerate(clusters)
    ]


def _average_world_up(
    reconstruction: SparseReconstructionResult,
    min_consistency: float,
) -> np.ndarray | None:
    """Average world-up direction from registered cameras.

    World-to-camera poses use ``x_cam = R X + t`` with OpenCV axes (+Y down,
    +Z viewing).  A camera's world-up direction is therefore
    ``-R^T [0, 1, 0]``.  Returns a unit vector, or ``None`` when no camera
    provides a finite direction or the normalised mean direction length is
    below ``min_consistency`` (inconsistent upright estimates).
    """

    up_sum = np.zeros(3, dtype=np.float64)
    count = 0
    down_camera = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    for camera in reconstruction.cameras:
        rotation = np.asarray(camera.rotation, dtype=np.float64)
        if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
            continue
        up_world = -(rotation.T @ down_camera)
        norm = float(np.linalg.norm(up_world))
        if not math.isfinite(norm) or norm <= _EPS:
            continue
        up_sum += up_world / norm
        count += 1
    if count == 0:
        return None
    mean_norm = float(np.linalg.norm(up_sum))
    if (
        not math.isfinite(mean_norm)
        or mean_norm <= _EPS
        or mean_norm / float(count) < min_consistency
    ):
        return None
    return up_sum / mean_norm


# ---------------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------------
def _warning(code: str, message: str) -> WarningMessage:
    return WarningMessage(code=code, message=message, stage=_STAGE)


def _plane_estimates(
    planes: list[_DetectedPlane],
    roles: dict[int, str] | None = None,
) -> list[PlaneEstimate]:
    roles = roles or {}
    return [
        PlaneEstimate(
            normal=(
                float(plane.normal[0]),
                float(plane.normal[1]),
                float(plane.normal[2]),
            ),
            offset=float(plane.offset),
            inlier_count=int(plane.inlier_count),
            rms_residual_m=float(plane.rms_residual_m),
            role=roles.get(index),
        )
        for index, plane in enumerate(planes)
    ]


def _unavailable(
    room_id: str,
    points_total: int,
    error: str,
    *,
    warnings: list[WarningMessage] | None = None,
    scale_calibration: ScaleCalibrationRecord | None = None,
    planes: list[PlaneEstimate] | None = None,
) -> RoomEstimationResult:
    combined = list(warnings or [])
    if not any(
        warning.code == "ROOM_ESTIMATION_UNAVAILABLE" for warning in combined
    ):
        combined.append(
            _warning(
                "ROOM_ESTIMATION_UNAVAILABLE",
                error,
            )
        )
    return RoomEstimationResult(
        room_id=room_id,
        available=False,
        dimensions=None,
        scale_calibration=scale_calibration,
        planes=list(planes or []),
        points_total=int(points_total),
        points_used=0,
        warnings=combined,
        error=error,
    )


def _pair_separation(planes: list[_DetectedPlane], pair: _DirectionCluster) -> float:
    first, second = pair.plane_indices
    plane_a = planes[first]
    plane_b = planes[second]
    # Normals are sign-canonicalised so parallel planes share orientation and
    # the separation is the difference of their signed offsets along the axis.
    return abs(float(plane_b.offset) - float(plane_a.offset))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def estimate_room_dimensions(
    room_id: str,
    reconstruction: SparseReconstructionResult,
    reference: ReferenceCalibration,
    *,
    max_match_distance_px: float = 25.0,
    plane_distance_threshold_m: float = 0.05,
    ransac_iterations: int = 2000,
    min_plane_inliers: int = 12,
    max_planes: int = 12,
    plane_merge_angle_deg: float = 8.0,
    plane_merge_offset_m: float = 0.08,
    parallel_tolerance_deg: float = 12.0,
    orthogonality_tolerance_deg: float = 12.0,
    upright_tolerance_deg: float = 20.0,
    min_upright_consistency: float = 0.2,
    rng_seed: int = 0,
) -> RoomEstimationResult:
    """Estimate unverified rectangular room dimensions from a sparse scene.

    Expected evidence/calibration failures return an unavailable
    :class:`RoomEstimationResult` (``available=False``, ``dimensions=None``,
    explicit ``error``) rather than raising.  Invalid programmer arguments
    (wrong model types, unsafe ``room_id``, bad tuning parameters) raise
    ``TypeError``/``ValueError``.

    Returned dimensions are ``vision_estimated`` and ``verified=False``.
    Uncertainty for an extent between two planes is
    ``hypot(rms_a, rms_b)`` of the fitted planes' measured RMS residuals in
    meters; it is a conservative residual-spread propagation, not a
    probabilistic confidence interval.
    """

    _validate_room_id(room_id)
    if not isinstance(reconstruction, SparseReconstructionResult):
        raise TypeError("reconstruction must be a SparseReconstructionResult")
    if not isinstance(reference, ReferenceCalibration):
        raise TypeError("reference must be a ReferenceCalibration")

    max_match_distance_px = _require_positive_float(
        "max_match_distance_px", max_match_distance_px
    )
    plane_distance_threshold_m = _require_positive_float(
        "plane_distance_threshold_m", plane_distance_threshold_m
    )
    ransac_iterations = _require_int("ransac_iterations", ransac_iterations, 1)
    min_plane_inliers = _require_int("min_plane_inliers", min_plane_inliers, 3)
    max_planes = _require_int("max_planes", max_planes, 6)
    plane_merge_angle_deg = _require_tolerance_deg(
        "plane_merge_angle_deg", plane_merge_angle_deg
    )
    plane_merge_offset_m = _require_nonnegative_float(
        "plane_merge_offset_m", plane_merge_offset_m
    )
    parallel_tolerance_deg = _require_tolerance_deg(
        "parallel_tolerance_deg", parallel_tolerance_deg
    )
    orthogonality_tolerance_deg = _require_tolerance_deg(
        "orthogonality_tolerance_deg", orthogonality_tolerance_deg
    )
    upright_tolerance_deg = _require_tolerance_deg(
        "upright_tolerance_deg", upright_tolerance_deg
    )
    min_upright_consistency = _require_positive_float(
        "min_upright_consistency", min_upright_consistency
    )
    if min_upright_consistency > 1.0:
        raise ValueError("min_upright_consistency must be <= 1.0")
    rng_seed = _require_int("rng_seed", rng_seed, 0)

    points_total = len(reconstruction.points)
    if not reconstruction.available:
        message = (
            reconstruction.error
            or "Sparse reconstruction is unavailable; room dimensions cannot "
            "be estimated"
        )
        return _unavailable(
            room_id,
            points_total,
            f"Sparse reconstruction is unavailable: {message}",
            warnings=[_warning("RECONSTRUCTION_UNAVAILABLE", message)],
        )

    try:
        scaled, scale_record = calibrate_reconstruction_scale(
            reconstruction,
            reference,
            max_match_distance_px=max_match_distance_px,
        )
    except GeometryError as exc:
        message = f"Reference scale calibration failed: {exc.message}"
        return _unavailable(
            room_id,
            points_total,
            message,
            warnings=[
                _warning("SCALE_CALIBRATION_FAILED", exc.message),
            ],
        )

    scaled_points = np.asarray(
        [point.xyz for point in scaled.points], dtype=np.float64
    ).reshape(-1, 3)
    if scaled_points.shape[0] < 3:
        return _unavailable(
            room_id,
            points_total,
            (
                "Insufficient scaled 3D points for plane detection: "
                f"{scaled_points.shape[0]} point(s), need at least 3"
            ),
            warnings=[
                _warning(
                    "INSUFFICIENT_POINTS",
                    f"Only {scaled_points.shape[0]} scaled point(s) available",
                )
            ],
            scale_calibration=scale_record,
        )

    rng = np.random.default_rng(seed=rng_seed)
    detected = _detect_planes(
        scaled_points,
        distance_threshold_m=plane_distance_threshold_m,
        ransac_iterations=ransac_iterations,
        min_inliers=min_plane_inliers,
        max_planes=max_planes,
        merge_angle_deg=plane_merge_angle_deg,
        merge_offset_m=plane_merge_offset_m,
        rng=rng,
    )
    plane_estimates = _plane_estimates(detected)

    if not detected:
        message = (
            "Insufficient planar evidence: no plane with at least "
            f"{min_plane_inliers} inliers was detected within "
            f"{plane_distance_threshold_m} m"
        )
        return _unavailable(
            room_id,
            points_total,
            message,
            warnings=[_warning("NO_VALID_PLANES", message)],
            scale_calibration=scale_record,
            planes=plane_estimates,
        )

    clusters = _cluster_directions(
        detected, parallel_tolerance_deg=parallel_tolerance_deg
    )
    oversized = [cluster for cluster in clusters if len(cluster.plane_indices) > 2]
    if oversized:
        message = (
            "Ambiguous parallel plane support: detected "
            f"{sorted((len(cluster.plane_indices) for cluster in oversized))} "
            "parallel planes in one direction; a rectangular room supports "
            "two opposing planes per axis"
        )
        return _unavailable(
            room_id,
            points_total,
            message,
            warnings=[_warning("AMBIGUOUS_PARALLEL_PLANES", message)],
            scale_calibration=scale_record,
            planes=plane_estimates,
        )

    pairs = [cluster for cluster in clusters if len(cluster.plane_indices) == 2]
    if len(pairs) < 3:
        message = (
            "Missing opposing plane pairs: found "
            f"{len(pairs)} parallel plane pair(s) but a rectangular room "
            "requires three (floor/ceiling and two opposing wall pairs)"
        )
        return _unavailable(
            room_id,
            points_total,
            message,
            warnings=[_warning("MISSING_PLANE_PAIRS", message)],
            scale_calibration=scale_record,
            planes=plane_estimates,
        )
    if len(pairs) > 3:
        message = (
            "Ambiguous plane directions: found "
            f"{len(pairs)} parallel plane pairs but a rectangular room "
            "supports exactly three orthogonal directions"
        )
        return _unavailable(
            room_id,
            points_total,
            message,
            warnings=[_warning("AMBIGUOUS_PLANE_DIRECTIONS", message)],
            scale_calibration=scale_record,
            planes=plane_estimates,
        )

    world_up = _average_world_up(scaled, min_upright_consistency)
    if world_up is None:
        message = (
            "Cannot establish the vertical axis: no registered camera poses "
            "provide a consistent upright world-up direction"
        )
        return _unavailable(
            room_id,
            points_total,
            message,
            warnings=[_warning("UPRIGHT_AXIS_UNAVAILABLE", message)],
            scale_calibration=scale_record,
            planes=plane_estimates,
        )

    vertical_pairs = [
        pair
        for pair in pairs
        if _line_angle_deg(pair.representative, world_up) <= upright_tolerance_deg
    ]
    if len(vertical_pairs) == 0:
        message = (
            "No opposing plane pair is consistent with the upright camera "
            f"world-up heuristic within {upright_tolerance_deg} degrees"
        )
        return _unavailable(
            room_id,
            points_total,
            message,
            warnings=[_warning("VERTICAL_PAIR_MISSING", message)],
            scale_calibration=scale_record,
            planes=plane_estimates,
        )
    if len(vertical_pairs) > 1:
        message = (
            "Ambiguous vertical axis: multiple parallel plane pairs align "
            "with the upright camera world-up heuristic"
        )
        return _unavailable(
            room_id,
            points_total,
            message,
            warnings=[_warning("AMBIGUOUS_VERTICAL_AXIS", message)],
            scale_calibration=scale_record,
            planes=plane_estimates,
        )
    vertical_pair = vertical_pairs[0]
    horizontal_pairs = [pair for pair in pairs if pair is not vertical_pair]

    for horizontal in horizontal_pairs:
        deviation = abs(
            90.0 - _line_angle_deg(vertical_pair.representative, horizontal.representative)
        )
        if deviation > orthogonality_tolerance_deg:
            message = (
                "Detected wall and vertical plane directions are not mutually "
                f"orthogonal within {orthogonality_tolerance_deg} degrees "
                "(Manhattan rectangular-room assumption violated)"
            )
            return _unavailable(
                room_id,
                points_total,
                message,
                warnings=[_warning("NON_ORTHOGONAL_PLANES", message)],
                scale_calibration=scale_record,
                planes=plane_estimates,
            )
    horizontal_deviation = abs(
        90.0
        - _line_angle_deg(
            horizontal_pairs[0].representative, horizontal_pairs[1].representative
        )
    )
    if horizontal_deviation > orthogonality_tolerance_deg:
        message = (
            "Detected horizontal wall plane directions are not mutually "
            f"orthogonal within {orthogonality_tolerance_deg} degrees "
            "(Manhattan rectangular-room assumption violated)"
        )
        return _unavailable(
            room_id,
            points_total,
            message,
            warnings=[_warning("NON_ORTHOGONAL_PLANES", message)],
            scale_calibration=scale_record,
            planes=plane_estimates,
        )

    height_m = _pair_separation(detected, vertical_pair)
    horizontal_extents = [
        (_pair_separation(detected, pair), pair) for pair in horizontal_pairs
    ]
    horizontal_extents.sort(key=lambda item: (item[0], item[1].plane_indices))
    width_m, width_pair = horizontal_extents[0]
    length_m, length_pair = horizontal_extents[1]

    try:
        width_m, length_m, height_m = validate_room_dimension_values(
            width_m, length_m, height_m
        )
    except GeometryError as exc:
        message = (
            "Estimated plane-pair separations are not valid room dimensions: "
            f"{exc.message}"
        )
        return _unavailable(
            room_id,
            points_total,
            message,
            warnings=[_warning("INVALID_ESTIMATED_DIMENSIONS", message)],
            scale_calibration=scale_record,
            planes=plane_estimates,
        )

    def pair_uncertainty(pair: _DirectionCluster) -> float:
        first, second = pair.plane_indices
        uncertainty = math.hypot(
            detected[first].rms_residual_m, detected[second].rms_residual_m
        )
        if not math.isfinite(uncertainty) or uncertainty < 0.0:
            return 0.0
        return float(uncertainty)

    width_uncertainty = pair_uncertainty(width_pair)
    length_uncertainty = pair_uncertainty(length_pair)
    height_uncertainty = pair_uncertainty(vertical_pair)

    roles: dict[int, str] = {}
    for plane_index in vertical_pair.plane_indices:
        roles[plane_index] = "vertical"
    for plane_index in width_pair.plane_indices:
        roles[plane_index] = "width"
    for plane_index in length_pair.plane_indices:
        roles[plane_index] = "length"
    numbered_planes = _plane_estimates(detected, roles)

    used_indices = sorted(
        {
            int(index)
            for pair in (vertical_pair, width_pair, length_pair)
            for plane_index in pair.plane_indices
            for index in detected[plane_index].inlier_indices
        }
    )
    points_used = len(used_indices)
    if points_used > points_total:  # pragma: no cover - defensive invariant
        points_used = points_total

    dimensions = EstimatedRoomDimensions(
        width=DimensionEstimate(
            value_m=width_m,
            uncertainty_m=width_uncertainty,
            note=(
                "Estimated from opposing horizontal plane-pair offset "
                "separation after reference scale calibration; smaller "
                "horizontal extent assigned to width."
            ),
        ),
        length=DimensionEstimate(
            value_m=length_m,
            uncertainty_m=length_uncertainty,
            note=(
                "Estimated from opposing horizontal plane-pair offset "
                "separation after reference scale calibration; larger "
                "horizontal extent assigned to length."
            ),
        ),
        height=DimensionEstimate(
            value_m=height_m,
            uncertainty_m=height_uncertainty,
            note=(
                "Estimated from the upright vertical plane-pair offset "
                "separation after reference scale calibration."
            ),
        ),
    )

    warnings = [
        _warning(
            "ROOM_AXIS_HEURISTIC",
            "Width/length were assigned by horizontal extent order "
            "(smaller = width, larger = length) and vertical was chosen from "
            "the upright camera world-up heuristic; absolute reconstruction "
            "orientation was not recovered.",
        )
    ]
    return RoomEstimationResult(
        room_id=room_id,
        available=True,
        dimensions=dimensions,
        scale_calibration=scale_record,
        planes=numbered_planes,
        points_total=points_total,
        points_used=points_used,
        warnings=warnings,
        error=None,
    )
