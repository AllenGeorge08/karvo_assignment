"""CPU-only sparse Structure-from-Motion for RoomVision.

Public entry point: :func:`reconstruct_sparse_scene`.

The service consumes the same keyframes as the 2D vision pipeline (either the
``selected_frames`` of a ``VideoProcessingResult`` or an explicit sequence of
``ExtractedFrame`` objects) and returns the shared
``SparseReconstructionResult`` contract.

Scope and conventions
---------------------
- This is a sparse, *unscaled* reconstruction in arbitrary units.  No metric
  dimensions, room planes, wall orientations or confidence scores are produced
  here.  ``scale_calibrated`` is always ``False``.
- Camera poses use the world-to-camera convention::

      x_cam = R @ X_world + t

  with OpenCV camera axes (+X right, +Y down, +Z viewing direction).  The
  first camera registered in the initialization pair is the world origin:
  ``R = I``, ``t = 0``.  Other cameras are expressed in that frame.
- Intrinsics are approximated from the actual decoded image dimensions (after
  optional working-resolution downscaling) and a configurable assumed
  horizontal field of view.  No camera calibration target is used.
- CPU-only OpenCV + NumPy.  SIFT is used when available, otherwise ORB.
  OpenCV RNG is seeded for deterministic RANSAC behaviour where feasible.
- Expected processing failures (empty/unreadable/low-texture frames,
  insufficient overlap, failed initialization, too few registered frames or
  points, high reprojection error) never raise; they return
  ``available=False`` with explicit warnings and an ``error`` message.
- Invalid programmer/input arguments (unsafe ``room_id``, bad tuning
  parameters, wrong ``frames`` type) raise ``ValueError`` / ``TypeError``
  before touching the filesystem.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.schemas import (
    CameraIntrinsics,
    CameraPose,
    ExtractedFrame,
    PointObservation,
    ReconstructionPoint,
    SparseReconstructionMetrics,
    SparseReconstructionResult,
    VideoProcessingResult,
    WarningMessage,
)

__all__ = [
    "reconstruct_sparse_scene",
    "build_camera_intrinsics",
    "compose_pose",
]

_STAGE = "vision"
_MAX_POINT_COORD = 1e6
_EPS = 1e-9

DEFAULT_ASSUMED_HORIZONTAL_FOV_DEG = 65.0
DEFAULT_MAX_FRAMES = 60
DEFAULT_MAX_FEATURES = 2000
DEFAULT_MATCH_RATIO = 0.75
DEFAULT_MIN_GOOD_MATCHES = 30
DEFAULT_MIN_INLIERS = 20
DEFAULT_MAX_REPROJECTION_ERROR_PX = 4.0
DEFAULT_MIN_REGISTERED_FRAMES = 3
DEFAULT_MIN_POINTS = 30
DEFAULT_MAX_POINTS = 5000
DEFAULT_MAX_WORKING_DIMENSION = 1280
DEFAULT_MIN_TEXTURE_SCORE = 5.0
DEFAULT_MIN_FRAME_FEATURES = 8
DEFAULT_MATCH_WINDOW = 3
DEFAULT_RANSAC_THRESHOLD_PX = 1.5
DEFAULT_MIN_TRIANGULATION_ANGLE_DEG = 1.0
DEFAULT_MAX_INIT_CANDIDATES = 12
DEFAULT_RNG_SEED = 0


@dataclass(frozen=True)
class _PreparedFrame:
    index: int
    frame: ExtractedFrame
    points: np.ndarray  # (N, 2) float64 pixel coordinates
    descriptors: np.ndarray
    descriptor_norm: int


@dataclass(frozen=True)
class _PairMatches:
    idx_a: np.ndarray  # indices into frame a (a < b)
    idx_b: np.ndarray  # indices into frame b
    count: int


@dataclass
class _Observation:
    frame_idx: int
    keypoint_idx: int
    x_px: float
    y_px: float
    reprojection_error_px: float


@dataclass
class _PointState:
    point_id: str
    xyz: np.ndarray
    observations: list[_Observation] = field(default_factory=list)
    frames: set[int] = field(default_factory=set)


@dataclass
class _CameraState:
    frame_idx: int
    rotation: np.ndarray  # 3x3 world-to-camera
    translation: np.ndarray  # (3,) world-to-camera
    inlier_count: int


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------
def _validate_room_id(room_id: str) -> str:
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


def _require_optional_int(name: str, value: Any, minimum: int) -> int | None:
    if value is None:
        return None
    return _require_int(name, value, minimum)


def _require_float(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: bool = False,
    exclusive_maximum: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None:
        if exclusive_minimum and number <= minimum:
            raise ValueError(f"{name} must be > {minimum}")
        if not exclusive_minimum and number < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None:
        if exclusive_maximum and number >= maximum:
            raise ValueError(f"{name} must be < {maximum}")
        if not exclusive_maximum and number > maximum:
            raise ValueError(f"{name} must be <= {maximum}")
    return number


def _validate_parameters(
    *,
    assumed_horizontal_fov_deg: float,
    max_frames: int | None,
    max_features: int,
    match_ratio: float,
    min_good_matches: int,
    min_inliers: int,
    max_reprojection_error_px: float,
    min_registered_frames: int,
    min_points: int,
    max_points: int,
    max_working_dimension: int,
    min_texture_score: float,
    min_frame_features: int,
    match_window: int,
    ransac_threshold_px: float,
    min_triangulation_angle_deg: float,
    rng_seed: int,
) -> None:
    _require_float(
        "assumed_horizontal_fov_deg",
        assumed_horizontal_fov_deg,
        minimum=0.0,
        maximum=180.0,
        exclusive_minimum=True,
        exclusive_maximum=True,
    )
    _require_optional_int("max_frames", max_frames, 2)
    _require_int("max_features", max_features, 8)
    _require_float(
        "match_ratio",
        match_ratio,
        minimum=0.0,
        maximum=1.0,
        exclusive_minimum=True,
        exclusive_maximum=True,
    )
    _require_int("min_good_matches", min_good_matches, 5)
    _require_int("min_inliers", min_inliers, 5)
    _require_float(
        "max_reprojection_error_px",
        max_reprojection_error_px,
        minimum=0.0,
        exclusive_minimum=True,
    )
    _require_int("min_registered_frames", min_registered_frames, 2)
    _require_int("min_points", min_points, 1)
    _require_int("max_points", max_points, 1)
    _require_int("max_working_dimension", max_working_dimension, 32)
    _require_float("min_texture_score", min_texture_score, minimum=0.0)
    _require_int("min_frame_features", min_frame_features, 4)
    _require_int("match_window", match_window, 1)
    _require_float(
        "ransac_threshold_px",
        ransac_threshold_px,
        minimum=0.0,
        exclusive_minimum=True,
    )
    _require_float(
        "min_triangulation_angle_deg",
        min_triangulation_angle_deg,
        minimum=0.0,
        maximum=90.0,
        exclusive_maximum=True,
    )
    _require_int("rng_seed", rng_seed, 0)


def _normalize_input_frames(
    frames: Sequence[ExtractedFrame] | VideoProcessingResult,
) -> list[ExtractedFrame]:
    if isinstance(frames, VideoProcessingResult):
        sequence: list[ExtractedFrame] = list(frames.selected_frames)
    elif isinstance(frames, Sequence) and not isinstance(frames, (str, bytes, bytearray)):
        sequence = list(frames)
        for item in sequence:
            if not isinstance(item, ExtractedFrame):
                raise TypeError("frames must contain ExtractedFrame instances")
    else:
        raise TypeError(
            "frames must be a Sequence[ExtractedFrame] or VideoProcessingResult"
        )

    indexed = list(enumerate(sequence))
    indexed.sort(key=lambda pair: (pair[1].timestamp_s, pair[1].frame_id, pair[0]))
    return [frame for _, frame in indexed]


def _limit_frames(
    frames: list[ExtractedFrame], max_frames: int | None
) -> tuple[list[ExtractedFrame], int]:
    total = len(frames)
    if max_frames is None or total <= max_frames:
        return frames, 0
    if max_frames == 1:
        selected = [frames[0]]
    else:
        indices = sorted(
            {
                int(round(index * (total - 1) / (max_frames - 1)))
                for index in range(max_frames)
            }
        )
        selected = [frames[index] for index in indices]
    return selected, total - len(selected)


# ---------------------------------------------------------------------------
# Geometry / math helpers
# ---------------------------------------------------------------------------
def build_camera_intrinsics(
    width_px: int,
    height_px: int,
    assumed_horizontal_fov_deg: float = DEFAULT_ASSUMED_HORIZONTAL_FOV_DEG,
) -> CameraIntrinsics:
    """Build approximate centered pinhole intrinsics for an image size.

    ``fx = fy = (width / 2) / tan(horizontal_fov / 2)`` with the principal
    point at the image center.  This is an explicit assumption, not camera
    calibration.
    """

    if isinstance(width_px, bool) or not isinstance(width_px, int) or width_px <= 0:
        raise ValueError("width_px must be a positive integer")
    if isinstance(height_px, bool) or not isinstance(height_px, int) or height_px <= 0:
        raise ValueError("height_px must be a positive integer")
    fov = _require_float(
        "assumed_horizontal_fov_deg",
        assumed_horizontal_fov_deg,
        minimum=0.0,
        maximum=180.0,
        exclusive_minimum=True,
        exclusive_maximum=True,
    )
    half_fov_rad = math.radians(fov) / 2.0
    focal = (float(width_px) / 2.0) / math.tan(half_fov_rad)
    cx = float(width_px) / 2.0
    cy = float(height_px) / 2.0
    note = (
        "Approximate uncalibrated pinhole intrinsics from decoded image size "
        f"{width_px}x{height_px}: fx=fy=(width/2)/tan(assumed_horizontal_fov_deg/2) "
        f"with assumed horizontal FOV {fov:.2f} deg, square pixels and principal "
        "point at image center. Not camera-calibrated."
    )
    return CameraIntrinsics(
        width_px=width_px,
        height_px=height_px,
        fx_px=float(focal),
        fy_px=float(focal),
        cx_px=float(cx),
        cy_px=float(cy),
        assumed_horizontal_fov_deg=float(fov),
        note=note,
    )


def _intrinsics_matrix(intrinsics: CameraIntrinsics) -> np.ndarray:
    return np.array(
        [
            [intrinsics.fx_px, 0.0, intrinsics.cx_px],
            [0.0, intrinsics.fy_px, intrinsics.cy_px],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def compose_pose(
    rotation_a: np.ndarray,
    translation_a: np.ndarray,
    rotation_rel: np.ndarray,
    translation_rel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose world-to-camera poses.

    If pose A maps world to camera A (``x_a = R_a X + t_a``) and the relative
    pose maps camera A coordinates to camera B (``x_b = R_rel x_a + t_rel``),
    the world-to-camera-B pose is ``(R_rel R_a, R_rel t_a + t_rel)``.
    """

    ra = np.asarray(rotation_a, dtype=np.float64)
    ta = np.asarray(translation_a, dtype=np.float64).reshape(3)
    rr = np.asarray(rotation_rel, dtype=np.float64)
    tr = np.asarray(translation_rel, dtype=np.float64).reshape(3)
    if ra.shape != (3, 3) or rr.shape != (3, 3):
        raise ValueError("rotations must be 3x3 matrices")
    if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(rr))):
        raise ValueError("rotations must be finite")
    if not (np.all(np.isfinite(ta)) and np.all(np.isfinite(tr))):
        raise ValueError("translations must be finite")
    rotation = rr @ ra
    translation = rr @ ta + tr
    return rotation, translation


def _project_single(
    xyz: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    intrinsics_matrix: np.ndarray,
) -> tuple[float, float, float] | None:
    point = np.asarray(xyz, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(point)):
        return None
    cam = rotation @ point + translation
    depth = float(cam[2])
    if not math.isfinite(depth) or depth <= _EPS:
        return None
    fx = float(intrinsics_matrix[0, 0])
    fy = float(intrinsics_matrix[1, 1])
    cx = float(intrinsics_matrix[0, 2])
    cy = float(intrinsics_matrix[1, 2])
    x_px = fx * (float(cam[0]) / depth) + cx
    y_px = fy * (float(cam[1]) / depth) + cy
    if not (math.isfinite(x_px) and math.isfinite(y_px)):
        return None
    return x_px, y_px, depth


def _project_array(
    points_xyz: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    intrinsics_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        cam = points @ rotation.T + translation
        z = cam[:, 2]
        safe_z = np.where(z > _EPS, z, np.nan)
        x_px = intrinsics_matrix[0, 0] * (cam[:, 0] / safe_z) + intrinsics_matrix[0, 2]
        y_px = intrinsics_matrix[1, 1] * (cam[:, 1] / safe_z) + intrinsics_matrix[1, 2]
        pixels = np.stack([x_px, y_px], axis=1)
    return pixels, z


def _triangulate_points(
    pixels_a: np.ndarray,
    pixels_b: np.ndarray,
    rotation_a: np.ndarray,
    translation_a: np.ndarray,
    rotation_b: np.ndarray,
    translation_b: np.ndarray,
    intrinsics_matrix: np.ndarray,
    *,
    min_triangulation_angle_deg: float,
    max_reprojection_error_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate corresponding pixels from two known world-to-camera poses.

    Returns ``(xyz, valid, error_a_px, error_b_px)``.  Invalid entries have
    zero coordinates, ``False`` validity and NaN errors.  A point is valid
    only when it is finite, in front of both cameras, has sufficient parallax
    and reprojects within ``max_reprojection_error_px`` in both views.
    """

    pa = np.asarray(pixels_a, dtype=np.float64).reshape(-1, 2)
    pb = np.asarray(pixels_b, dtype=np.float64).reshape(-1, 2)
    count = int(pa.shape[0])
    xyz_out = np.zeros((count, 3), dtype=np.float64)
    valid_out = np.zeros(count, dtype=bool)
    err_a_out = np.full(count, np.nan, dtype=np.float64)
    err_b_out = np.full(count, np.nan, dtype=np.float64)
    if count == 0 or pb.shape[0] != count:
        return xyz_out, valid_out, err_a_out, err_b_out

    projection_a = intrinsics_matrix @ np.hstack(
        [rotation_a, translation_a.reshape(3, 1)]
    )
    projection_b = intrinsics_matrix @ np.hstack(
        [rotation_b, translation_b.reshape(3, 1)]
    )
    try:
        homogeneous = cv2.triangulatePoints(
            projection_a, projection_b, pa.T, pb.T
        )
    except (cv2.error, ValueError):
        return xyz_out, valid_out, err_a_out, err_b_out
    if homogeneous is None or homogeneous.shape != (4, count):
        return xyz_out, valid_out, err_a_out, err_b_out
    w = homogeneous[3, :]
    finite_w = np.isfinite(w) & (np.abs(w) > 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = (homogeneous[:3, :] / w).T
    finite_xyz = np.all(np.isfinite(xyz), axis=1) & finite_w
    if not np.any(finite_xyz):
        return xyz_out, valid_out, err_a_out, err_b_out

    cam_a = xyz @ rotation_a.T + translation_a
    cam_b = xyz @ rotation_b.T + translation_b
    depth_a = cam_a[:, 2]
    depth_b = cam_b[:, 2]

    proj_a, _ = _project_array(xyz, rotation_a, translation_a, intrinsics_matrix)
    proj_b, _ = _project_array(xyz, rotation_b, translation_b, intrinsics_matrix)
    with np.errstate(invalid="ignore"):
        err_a = np.linalg.norm(proj_a - pa, axis=1)
        err_b = np.linalg.norm(proj_b - pb, axis=1)

    center_a = -(rotation_a.T @ translation_a)
    center_b = -(rotation_b.T @ translation_b)
    ray_a = xyz - center_a
    ray_b = xyz - center_b
    norm_a = np.linalg.norm(ray_a, axis=1)
    norm_b = np.linalg.norm(ray_b, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_angle = np.sum(ray_a * ray_b, axis=1) / (norm_a * norm_b)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle_deg = np.degrees(np.arccos(cos_angle))
    max_abs_coord = np.max(np.abs(xyz), axis=1)

    valid = (
        finite_xyz
        & np.isfinite(depth_a)
        & np.isfinite(depth_b)
        & (depth_a > _EPS)
        & (depth_b > _EPS)
        & np.isfinite(err_a)
        & np.isfinite(err_b)
        & np.isfinite(angle_deg)
        & (norm_a > _EPS)
        & (norm_b > _EPS)
        & (angle_deg >= float(min_triangulation_angle_deg))
        & (err_a <= float(max_reprojection_error_px))
        & (err_b <= float(max_reprojection_error_px))
        & (max_abs_coord <= _MAX_POINT_COORD)
    )

    xyz_out[valid] = xyz[valid]
    valid_out = valid
    err_a_out[valid] = err_a[valid]
    err_b_out[valid] = err_b[valid]
    return xyz_out, valid_out, err_a_out, err_b_out


# ---------------------------------------------------------------------------
# Image loading and feature extraction
# ---------------------------------------------------------------------------
def _warning(code: str, message: str) -> WarningMessage:
    return WarningMessage(code=code, message=message, stage=_STAGE)


def _resolve_frame_path(storage_root: Path, relative_path: str) -> Path | None:
    if not isinstance(relative_path, str) or not relative_path:
        return None
    if "\x00" in relative_path:
        return None
    try:
        root = storage_root.resolve()
        candidate = (root / Path(relative_path)).resolve()
        candidate.relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return None
    if candidate == root or not candidate.is_file():
        return None
    return candidate


def _load_frame_image(path: Path, max_dimension: int) -> np.ndarray | None:
    try:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    except (cv2.error, OSError):
        return None
    if (
        image is None
        or not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] < 1
        or image.shape[1] < 1
        or image.dtype != np.uint8
    ):
        return None
    height, width = image.shape[:2]
    longest = max(width, height)
    if longest > max_dimension:
        scale = max_dimension / float(longest)
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        try:
            image = cv2.resize(
                image, (new_width, new_height), interpolation=cv2.INTER_AREA
            )
        except cv2.error:
            return None
    return image


def _texture_score(image: np.ndarray) -> float:
    if image.size == 0:
        return 0.0
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except cv2.error:
        return 0.0
    if not math.isfinite(score) or score < 0.0:
        return 0.0
    return score


def _create_feature_detector(max_features: int) -> tuple[Any | None, int | None]:
    sift_factory = getattr(cv2, "SIFT_create", None)
    if callable(sift_factory):
        try:
            return sift_factory(nfeatures=max_features), cv2.NORM_L2
        except (AttributeError, TypeError, cv2.error):
            pass
    orb_factory = getattr(cv2, "ORB_create", None)
    if callable(orb_factory):
        try:
            return orb_factory(nfeatures=max_features), cv2.NORM_HAMMING
        except (AttributeError, TypeError, cv2.error):
            pass
    return None, None


def _detect_features(
    detector: Any, gray: np.ndarray
) -> tuple[tuple[Any, ...], np.ndarray | None]:
    try:
        keypoints, descriptors = detector.detectAndCompute(gray, None)
    except cv2.error:
        return (), None
    if not keypoints or descriptors is None or len(keypoints) == 0:
        return (), None
    return tuple(keypoints), descriptors


def _match_descriptors(
    first: _PreparedFrame,
    second: _PreparedFrame,
    match_ratio: float,
) -> _PairMatches | None:
    if len(first.points) < 2 or len(second.points) < 2:
        return None
    try:
        matcher = cv2.BFMatcher(first.descriptor_norm, crossCheck=False)
        knn = matcher.knnMatch(first.descriptors, second.descriptors, k=2)
    except cv2.error:
        return None

    good: list[Any] = []
    for pair in knn:
        if len(pair) < 2:
            continue
        best, runner_up = pair[0], pair[1]
        if best.distance < match_ratio * runner_up.distance:
            good.append(best)
    if len(good) < 5:
        return None
    good.sort(key=lambda match: (match.queryIdx, match.trainIdx, match.distance))
    idx_a = np.array([match.queryIdx for match in good], dtype=np.int64)
    idx_b = np.array([match.trainIdx for match in good], dtype=np.int64)
    pts_a = first.points[idx_a]
    pts_b = second.points[idx_b]
    valid = (
        np.all(np.isfinite(pts_a), axis=1)
        & np.all(np.isfinite(pts_b), axis=1)
        & (pts_a[:, 0] >= 0.0)
        & (pts_a[:, 1] >= 0.0)
        & (pts_b[:, 0] >= 0.0)
        & (pts_b[:, 1] >= 0.0)
    )
    if not np.all(valid):
        idx_a = idx_a[valid]
        idx_b = idx_b[valid]
    if len(idx_a) < 5:
        return None
    return _PairMatches(idx_a=idx_a, idx_b=idx_b, count=int(len(idx_a)))


# ---------------------------------------------------------------------------
# Relative pose and PnP
# ---------------------------------------------------------------------------
def _estimate_relative_pose(
    points_a: np.ndarray,
    points_b: np.ndarray,
    intrinsics_matrix: np.ndarray,
    *,
    ransac_threshold_px: float,
    rng_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Estimate relative pose ``x_b = R x_a + t`` from matched pixels."""

    pa = np.asarray(points_a, dtype=np.float64).reshape(-1, 2)
    pb = np.asarray(points_b, dtype=np.float64).reshape(-1, 2)
    if pa.shape[0] < 5 or pa.shape[0] != pb.shape[0]:
        return None
    if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
        return None
    cv2.setRNGSeed(int(rng_seed))
    try:
        essential, mask = cv2.findEssentialMat(
            pa,
            pb,
            intrinsics_matrix,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=float(ransac_threshold_px),
        )
    except cv2.error:
        return None
    if essential is None or mask is None:
        return None
    try:
        essential_arr = np.asarray(essential, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if essential_arr.shape != (3, 3) or not np.all(np.isfinite(essential_arr)):
        return None
    mask_arr = np.asarray(mask).reshape(-1).astype(bool)
    if mask_arr.shape[0] != pa.shape[0]:
        return None
    inlier_indices = np.flatnonzero(mask_arr)
    if inlier_indices.shape[0] < 5:
        return None

    cv2.setRNGSeed(int(rng_seed))
    try:
        _, rotation, translation, pose_mask = cv2.recoverPose(
            essential_arr,
            pa[inlier_indices],
            pb[inlier_indices],
            intrinsics_matrix,
        )
    except cv2.error:
        return None
    if rotation is None or translation is None or pose_mask is None:
        return None
    rotation_arr = np.asarray(rotation, dtype=np.float64)
    translation_arr = np.asarray(translation, dtype=np.float64).reshape(3)
    pose_mask_arr = np.asarray(pose_mask).reshape(-1).astype(bool)
    if rotation_arr.shape != (3, 3):
        return None
    if pose_mask_arr.shape[0] != inlier_indices.shape[0]:
        return None
    if not (
        np.all(np.isfinite(rotation_arr))
        and np.all(np.isfinite(translation_arr))
        and np.isfinite(float(np.linalg.det(rotation_arr)))
        and float(np.linalg.det(rotation_arr)) > 0.5
        and float(np.linalg.norm(translation_arr)) > _EPS
    ):
        return None
    # Re-orthogonalise slightly against numerical drift.
    try:
        u, _, vt = np.linalg.svd(rotation_arr)
        rotation_arr = u @ vt
        if np.linalg.det(rotation_arr) < 0.0:
            u[:, -1] *= -1.0
            rotation_arr = u @ vt
    except np.linalg.LinAlgError:
        return None
    full_mask = np.zeros(pa.shape[0], dtype=bool)
    full_mask[inlier_indices[pose_mask_arr]] = True
    if int(np.count_nonzero(full_mask)) < 5:
        return None
    return rotation_arr, translation_arr, full_mask


def _solve_pnp(
    object_points: np.ndarray,
    image_points: np.ndarray,
    intrinsics_matrix: np.ndarray,
    *,
    ransac_threshold_px: float,
    min_inliers: int,
    max_reprojection_error_px: float,
    rng_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    obj = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    if obj.shape[0] != img.shape[0] or obj.shape[0] < max(6, min_inliers):
        return None
    if not (np.all(np.isfinite(obj)) and np.all(np.isfinite(img))):
        return None

    cv2.setRNGSeed(int(rng_seed))
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj.reshape(-1, 1, 3),
            img.reshape(-1, 1, 2),
            intrinsics_matrix,
            None,
            iterationsCount=1000,
            reprojectionError=float(ransac_threshold_px),
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
    except cv2.error:
        return None
    if not ok or rvec is None or tvec is None or inliers is None:
        return None
    inlier_indices = np.asarray(inliers).reshape(-1).astype(int)
    if inlier_indices.shape[0] < min_inliers:
        return None
    if np.any(inlier_indices < 0) or np.any(inlier_indices >= obj.shape[0]):
        return None

    cv2.setRNGSeed(int(rng_seed))
    try:
        ok_refined, rvec_refined, tvec_refined = cv2.solvePnP(
            obj[inlier_indices].reshape(-1, 1, 3),
            img[inlier_indices].reshape(-1, 1, 2),
            intrinsics_matrix,
            None,
            rvec.copy(),
            tvec.copy(),
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        ok_refined = False
    if ok_refined and rvec_refined is not None and tvec_refined is not None:
        rvec = rvec_refined
        tvec = tvec_refined

    try:
        rotation, _ = cv2.Rodrigues(rvec)
    except cv2.error:
        return None
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(tvec, dtype=np.float64).reshape(3)
    if rotation.shape != (3, 3):
        return None
    if not (
        np.all(np.isfinite(rotation))
        and np.all(np.isfinite(translation))
        and float(np.linalg.det(rotation)) > 0.5
    ):
        return None

    projected, depth = _project_array(obj, rotation, translation, intrinsics_matrix)
    with np.errstate(invalid="ignore"):
        errors = np.linalg.norm(projected - img, axis=1)
    candidate_mask = np.zeros(obj.shape[0], dtype=bool)
    candidate_mask[inlier_indices] = True
    mask = (
        candidate_mask
        & np.isfinite(depth)
        & (depth > _EPS)
        & np.isfinite(errors)
        & (errors <= float(max_reprojection_error_px))
    )
    if int(np.count_nonzero(mask)) < min_inliers:
        return None
    return rotation, translation, mask


# ---------------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------------
def _unavailable_result(
    room_id: str,
    warnings: list[WarningMessage],
    message: str,
    *,
    intrinsics: CameraIntrinsics | None = None,
) -> SparseReconstructionResult:
    combined = list(warnings)
    if not any(item.code == "SFM_RECONSTRUCTION_UNAVAILABLE" for item in combined):
        combined.append(_warning("SFM_RECONSTRUCTION_UNAVAILABLE", message))
    return SparseReconstructionResult(
        room_id=room_id,
        available=False,
        intrinsics=intrinsics,
        registered_frame_ids=[],
        cameras=[],
        points=[],
        observations=[],
        metrics=SparseReconstructionMetrics(
            registered_frames=0,
            point_count=0,
            observation_count=0,
            mean_reprojection_error_px=None,
            median_reprojection_error_px=None,
        ),
        scale_calibrated=False,
        warnings=combined,
        error=message,
    )


def _oriented_matches(
    pairs: dict[tuple[int, int], _PairMatches],
    frame_a: int,
    frame_b: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    if frame_a == frame_b:
        return None
    if frame_a < frame_b:
        pair = pairs.get((frame_a, frame_b))
        if pair is None:
            return None
        return pair.idx_a, pair.idx_b
    pair = pairs.get((frame_b, frame_a))
    if pair is None:
        return None
    return pair.idx_b, pair.idx_a


def _observation_error(
    xyz: np.ndarray,
    camera: _CameraState,
    pixel: np.ndarray,
    intrinsics_matrix: np.ndarray,
) -> float | None:
    projected = _project_single(
        xyz, camera.rotation, camera.translation, intrinsics_matrix
    )
    if projected is None:
        return None
    x_hat, y_hat, _ = projected
    dx = x_hat - float(pixel[0])
    dy = y_hat - float(pixel[1])
    error = math.hypot(dx, dy)
    if not math.isfinite(error):
        return None
    return float(error)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def reconstruct_sparse_scene(
    frames: Sequence[ExtractedFrame] | VideoProcessingResult,
    room_id: str,
    room_storage_dir: Path | str,
    *,
    assumed_horizontal_fov_deg: float = DEFAULT_ASSUMED_HORIZONTAL_FOV_DEG,
    max_frames: int | None = DEFAULT_MAX_FRAMES,
    max_features: int = DEFAULT_MAX_FEATURES,
    match_ratio: float = DEFAULT_MATCH_RATIO,
    min_good_matches: int = DEFAULT_MIN_GOOD_MATCHES,
    min_inliers: int = DEFAULT_MIN_INLIERS,
    max_reprojection_error_px: float = DEFAULT_MAX_REPROJECTION_ERROR_PX,
    min_registered_frames: int = DEFAULT_MIN_REGISTERED_FRAMES,
    min_points: int = DEFAULT_MIN_POINTS,
    max_points: int = DEFAULT_MAX_POINTS,
    max_working_dimension: int = DEFAULT_MAX_WORKING_DIMENSION,
    min_texture_score: float = DEFAULT_MIN_TEXTURE_SCORE,
    min_frame_features: int = DEFAULT_MIN_FRAME_FEATURES,
    match_window: int = DEFAULT_MATCH_WINDOW,
    ransac_threshold_px: float = DEFAULT_RANSAC_THRESHOLD_PX,
    min_triangulation_angle_deg: float = DEFAULT_MIN_TRIANGULATION_ANGLE_DEG,
    max_init_candidates: int = DEFAULT_MAX_INIT_CANDIDATES,
    rng_seed: int = DEFAULT_RNG_SEED,
) -> SparseReconstructionResult:
    """Reconstruct a sparse, unscaled camera/point cloud from selected frames.

    Parameters match the shared ``SparseReconstructionResult`` contract.  The
    output cameras use the world-to-camera convention ``x_cam = R X + t`` with
    the first registered camera at the identity pose.  All coordinates are in
    arbitrary units and ``scale_calibrated`` is always ``False``.

    Raises
    ------
    ValueError
        Invalid ``room_id`` or tuning parameters.
    TypeError
        ``frames`` is not a ``VideoProcessingResult`` or a sequence of
        ``ExtractedFrame`` objects, or ``room_storage_dir`` has an invalid
        type.
    """

    _validate_room_id(room_id)
    if not isinstance(room_storage_dir, (str, Path)):
        raise TypeError("room_storage_dir must be a Path or str")
    _require_int("max_init_candidates", max_init_candidates, 1)
    _validate_parameters(
        assumed_horizontal_fov_deg=assumed_horizontal_fov_deg,
        max_frames=max_frames,
        max_features=max_features,
        match_ratio=match_ratio,
        min_good_matches=min_good_matches,
        min_inliers=min_inliers,
        max_reprojection_error_px=max_reprojection_error_px,
        min_registered_frames=min_registered_frames,
        min_points=min_points,
        max_points=max_points,
        max_working_dimension=max_working_dimension,
        min_texture_score=min_texture_score,
        min_frame_features=min_frame_features,
        match_window=match_window,
        ransac_threshold_px=ransac_threshold_px,
        min_triangulation_angle_deg=min_triangulation_angle_deg,
        rng_seed=rng_seed,
    )
    ordered_frames = _normalize_input_frames(frames)
    warnings: list[WarningMessage] = []
    storage = Path(room_storage_dir)

    if not ordered_frames:
        warnings.append(
            _warning(
                "SFM_INSUFFICIENT_FRAMES",
                "No frames were provided for sparse reconstruction",
            )
        )
        return _unavailable_result(
            room_id,
            warnings,
            "No frames were provided for sparse reconstruction",
        )

    deduped: list[ExtractedFrame] = []
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    for frame in ordered_frames:
        if frame.frame_id in seen_ids:
            duplicate_ids.append(frame.frame_id)
            continue
        seen_ids.add(frame.frame_id)
        deduped.append(frame)
    if duplicate_ids:
        warnings.append(
            _warning(
                "DUPLICATE_FRAME_ID",
                f"{len(duplicate_ids)} frame(s) with duplicate frame_id were "
                f"skipped: {', '.join(duplicate_ids[:5])}",
            )
        )

    limited_frames, dropped_count = _limit_frames(deduped, max_frames)
    if dropped_count:
        warnings.append(
            _warning(
                "FRAMES_LIMITED",
                f"{dropped_count} frame(s) were not processed to satisfy "
                f"max_frames={max_frames}",
            )
        )
    if len(limited_frames) < 2:
        message = (
            "At least two frames are required for sparse reconstruction; "
            f"received {len(limited_frames)}"
        )
        warnings.append(_warning("SFM_INSUFFICIENT_FRAMES", message))
        return _unavailable_result(room_id, warnings, message)

    cv2.setRNGSeed(int(rng_seed))
    detector, descriptor_norm = _create_feature_detector(max_features)
    if detector is None or descriptor_norm is None:
        message = "No OpenCV feature detector (SIFT/ORB) was available"
        warnings.append(_warning("FEATURE_DETECTOR_UNAVAILABLE", message))
        return _unavailable_result(room_id, warnings, message)

    intrinsics: CameraIntrinsics | None = None
    intrinsics_matrix: np.ndarray | None = None
    reference_shape: tuple[int, int] | None = None
    prepared: list[_PreparedFrame] = []
    unreadable_ids: list[str] = []
    low_texture_ids: list[str] = []
    dimension_mismatch_ids: list[str] = []

    for frame in limited_frames:
        path = _resolve_frame_path(storage, frame.image.relative_path)
        if path is None:
            unreadable_ids.append(frame.frame_id)
            continue
        image = _load_frame_image(path, max_working_dimension)
        if image is None:
            unreadable_ids.append(frame.frame_id)
            continue
        height, width = int(image.shape[0]), int(image.shape[1])
        if _texture_score(image) < min_texture_score:
            low_texture_ids.append(frame.frame_id)
            continue
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        except cv2.error:
            unreadable_ids.append(frame.frame_id)
            continue
        keypoints, descriptors = _detect_features(detector, gray)
        if len(keypoints) < min_frame_features or descriptors is None:
            low_texture_ids.append(frame.frame_id)
            continue
        points = np.array([kp.pt for kp in keypoints], dtype=np.float64).reshape(-1, 2)
        valid_points = (
            np.all(np.isfinite(points), axis=1)
            & (points[:, 0] >= 0.0)
            & (points[:, 1] >= 0.0)
        )
        if not np.all(valid_points):
            points = points[valid_points]
            try:
                descriptors = descriptors[valid_points]
            except (IndexError, TypeError):
                low_texture_ids.append(frame.frame_id)
                continue
        if points.shape[0] < min_frame_features:
            low_texture_ids.append(frame.frame_id)
            continue

        shape = (height, width)
        if reference_shape is None:
            reference_shape = shape
            intrinsics = build_camera_intrinsics(
                width, height, assumed_horizontal_fov_deg
            )
            intrinsics_matrix = _intrinsics_matrix(intrinsics)
        elif shape != reference_shape:
            dimension_mismatch_ids.append(frame.frame_id)
            continue
        prepared.append(
            _PreparedFrame(
                index=len(prepared),
                frame=frame,
                points=points,
                descriptors=descriptors,
                descriptor_norm=descriptor_norm,
            )
        )

    if unreadable_ids:
        warnings.append(
            _warning(
                "FRAME_IMAGE_UNREADABLE",
                f"{len(unreadable_ids)} frame image(s) could not be read or "
                f"were invalid: {', '.join(unreadable_ids[:5])}",
            )
        )
    if low_texture_ids:
        warnings.append(
            _warning(
                "LOW_TEXTURE_SCENE",
                f"{len(low_texture_ids)} frame(s) had too little texture or too "
                f"few features and were skipped: {', '.join(low_texture_ids[:5])}",
            )
        )
    if dimension_mismatch_ids:
        warnings.append(
            _warning(
                "FRAME_DIMENSION_MISMATCH",
                f"{len(dimension_mismatch_ids)} frame(s) did not match the "
                f"reference image dimensions and were skipped: "
                f"{', '.join(dimension_mismatch_ids[:5])}",
            )
        )

    if len(prepared) < 2 or intrinsics is None or intrinsics_matrix is None:
        if low_texture_ids and not unreadable_ids:
            message = "Fewer than two usable textured frames were available for sparse reconstruction"
        elif unreadable_ids and not low_texture_ids:
            message = "Fewer than two readable frame images were available for sparse reconstruction"
        else:
            message = (
                "Fewer than two usable frames were available for sparse "
                f"reconstruction ({len(prepared)} usable)"
            )
        warnings.append(_warning("SFM_INSUFFICIENT_FRAMES", message))
        return _unavailable_result(
            room_id, warnings, message, intrinsics=intrinsics
        )

    # Pairwise matching among temporally nearby keyframes.
    pairs: dict[tuple[int, int], _PairMatches] = {}
    frame_count = len(prepared)
    effective_window = min(match_window, frame_count - 1)
    for gap in range(1, effective_window + 1):
        for first_idx in range(frame_count - gap):
            second_idx = first_idx + gap
            matches = _match_descriptors(
                prepared[first_idx], prepared[second_idx], match_ratio
            )
            if matches is None or matches.count < min_good_matches:
                continue
            pairs[(first_idx, second_idx)] = matches

    if not pairs:
        message = (
            "No temporally nearby frame pair had enough ratio-test feature "
            f"matches (min_good_matches={min_good_matches}) to initialize SfM"
        )
        warnings.append(_warning("INSUFFICIENT_FRAME_OVERLAP", message))
        warnings.append(_warning("SFM_INITIALIZATION_FAILED", message))
        return _unavailable_result(
            room_id, warnings, message, intrinsics=intrinsics
        )

    # Choose the best initialization pair (highest triangulated point count,
    # then essential inlier count) among the strongest matching pairs.
    ranked_pairs = sorted(
        pairs.items(), key=lambda item: (-item[1].count, item[0][0], item[0][1])
    )[:max_init_candidates]
    identity = np.eye(3, dtype=np.float64)
    zero_translation = np.zeros(3, dtype=np.float64)
    best_init: (
        tuple[
            int,
            int,
            _PairMatches,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            int,
        ]
        | None
    ) = None
    best_init_key: tuple[int, int, int, int] | None = None

    for (first_idx, second_idx), matches in ranked_pairs:
        points_a = prepared[first_idx].points[matches.idx_a]
        points_b = prepared[second_idx].points[matches.idx_b]
        estimate = _estimate_relative_pose(
            points_a,
            points_b,
            intrinsics_matrix,
            ransac_threshold_px=ransac_threshold_px,
            rng_seed=rng_seed,
        )
        if estimate is None:
            continue
        rotation_rel, translation_rel, inlier_mask = estimate
        inlier_count = int(np.count_nonzero(inlier_mask))
        if inlier_count < min_inliers:
            continue
        xyz, valid, error_a, error_b = _triangulate_points(
            points_a[inlier_mask],
            points_b[inlier_mask],
            identity,
            zero_translation,
            rotation_rel,
            translation_rel,
            intrinsics_matrix,
            min_triangulation_angle_deg=min_triangulation_angle_deg,
            max_reprojection_error_px=max_reprojection_error_px,
        )
        triangulated_count = int(np.count_nonzero(valid))
        if triangulated_count < 1:
            continue
        key = (
            triangulated_count,
            inlier_count,
            -first_idx,
            -second_idx,
        )
        if best_init_key is None or key > best_init_key:
            best_init_key = key
            best_init = (
                first_idx,
                second_idx,
                matches,
                rotation_rel,
                translation_rel,
                inlier_mask,
                xyz,
                valid,
                error_a,
                error_b,
                inlier_count,
            )

    if best_init is None:
        message = (
            "Could not initialize a two-view reconstruction with enough "
            f"essential-matrix inliers (min_inliers={min_inliers}) and "
            "triangulable positive-depth points"
        )
        warnings.append(_warning("SFM_INITIALIZATION_FAILED", message))
        return _unavailable_result(
            room_id, warnings, message, intrinsics=intrinsics
        )

    (
        init_first,
        init_second,
        init_matches,
        rotation_rel,
        translation_rel,
        init_inlier_mask,
        init_xyz,
        init_valid,
        init_error_a,
        init_error_b,
        init_inlier_count,
    ) = best_init

    cameras: dict[int, _CameraState] = {
        init_first: _CameraState(
            init_first, identity.copy(), zero_translation.copy(), init_inlier_count
        ),
        init_second: _CameraState(
            init_second,
            np.asarray(rotation_rel, dtype=np.float64),
            np.asarray(translation_rel, dtype=np.float64),
            init_inlier_count,
        ),
    }
    kp_to_point: dict[tuple[int, int], str] = {}
    point_states: dict[str, _PointState] = {}
    next_point_number = 1

    def make_point_id() -> str:
        nonlocal next_point_number
        point_id = f"p{next_point_number:06d}"
        next_point_number += 1
        return point_id

    def add_point(
        xyz_value: np.ndarray,
        observations: list[_Observation],
        frame_indices: tuple[int, int],
    ) -> str | None:
        if len(point_states) >= max_points:
            return None
        if not np.all(np.isfinite(xyz_value)):
            return None
        point_id = make_point_id()
        state = _PointState(
            point_id=point_id,
            xyz=np.asarray(xyz_value, dtype=np.float64).reshape(3),
            observations=list(observations),
            frames=set(frame_indices),
        )
        point_states[point_id] = state
        for obs in state.observations:
            kp_to_point[(obs.frame_idx, obs.keypoint_idx)] = point_id
        return point_id

    init_inlier_orig_indices = np.flatnonzero(init_inlier_mask)
    for valid_pos in np.flatnonzero(init_valid):
        if len(point_states) >= max_points:
            break
        original_match_index = int(init_inlier_orig_indices[int(valid_pos)])
        kp_first = int(init_matches.idx_a[original_match_index])
        kp_second = int(init_matches.idx_b[original_match_index])
        if (init_first, kp_first) in kp_to_point or (
            init_second,
            kp_second,
        ) in kp_to_point:
            continue
        pixel_first = prepared[init_first].points[kp_first]
        pixel_second = prepared[init_second].points[kp_second]
        if not (
            math.isfinite(float(init_error_a[valid_pos]))
            and math.isfinite(float(init_error_b[valid_pos]))
        ):
            continue
        observations = [
            _Observation(
                frame_idx=init_first,
                keypoint_idx=kp_first,
                x_px=float(pixel_first[0]),
                y_px=float(pixel_first[1]),
                reprojection_error_px=float(init_error_a[valid_pos]),
            ),
            _Observation(
                frame_idx=init_second,
                keypoint_idx=kp_second,
                x_px=float(pixel_second[0]),
                y_px=float(pixel_second[1]),
                reprojection_error_px=float(init_error_b[valid_pos]),
            ),
        ]
        add_point(
            init_xyz[valid_pos],
            observations,
            (init_first, init_second),
        )

    def gather_correspondences(
        frame_idx: int,
    ) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
        candidates: list[tuple[int, str]] = []
        for registered_idx in sorted(cameras):
            oriented = _oriented_matches(pairs, frame_idx, registered_idx)
            if oriented is None:
                continue
            idx_frame, idx_registered = oriented
            for kp_frame, kp_registered in zip(idx_frame, idx_registered):
                point_id = kp_to_point.get((registered_idx, int(kp_registered)))
                if point_id is not None:
                    candidates.append((int(kp_frame), point_id))
        candidates.sort(key=lambda item: (item[0], item[1]))
        seen_kp: set[int] = set()
        seen_points: set[str] = set()
        object_points: list[np.ndarray] = []
        image_points: list[np.ndarray] = []
        keypoint_indices: list[int] = []
        point_ids: list[str] = []
        for kp_index, point_id in candidates:
            if kp_index in seen_kp or point_id in seen_points:
                continue
            state = point_states.get(point_id)
            if state is None:
                continue
            pixel = prepared[frame_idx].points[kp_index]
            if not (math.isfinite(float(pixel[0])) and math.isfinite(float(pixel[1]))):
                continue
            seen_kp.add(kp_index)
            seen_points.add(point_id)
            object_points.append(state.xyz)
            image_points.append(pixel)
            keypoint_indices.append(kp_index)
            point_ids.append(point_id)
        if not object_points:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64),
                [],
                [],
            )
        return (
            np.asarray(object_points, dtype=np.float64).reshape(-1, 3),
            np.asarray(image_points, dtype=np.float64).reshape(-1, 2),
            keypoint_indices,
            point_ids,
        )

    def integrate_frame(frame_idx: int) -> None:
        for registered_idx in sorted(list(cameras.keys())):
            if registered_idx == frame_idx:
                continue
            oriented = _oriented_matches(pairs, frame_idx, registered_idx)
            if oriented is None:
                continue
            idx_frame, idx_registered = oriented
            for kp_frame_raw, kp_registered_raw in zip(idx_frame, idx_registered):
                kp_frame = int(kp_frame_raw)
                kp_registered = int(kp_registered_raw)
                point_frame = kp_to_point.get((frame_idx, kp_frame))
                point_registered = kp_to_point.get((registered_idx, kp_registered))
                if point_frame is not None and point_registered is not None:
                    continue
                if point_registered is not None and point_frame is None:
                    state = point_states[point_registered]
                    if frame_idx in state.frames:
                        continue
                    pixel = prepared[frame_idx].points[kp_frame]
                    error = _observation_error(
                        state.xyz, cameras[frame_idx], pixel, intrinsics_matrix
                    )
                    if error is None or error > max_reprojection_error_px:
                        continue
                    state.observations.append(
                        _Observation(
                            frame_idx=frame_idx,
                            keypoint_idx=kp_frame,
                            x_px=float(pixel[0]),
                            y_px=float(pixel[1]),
                            reprojection_error_px=float(error),
                        )
                    )
                    state.frames.add(frame_idx)
                    kp_to_point[(frame_idx, kp_frame)] = point_registered
                    continue
                if point_frame is not None and point_registered is None:
                    state = point_states[point_frame]
                    if registered_idx in state.frames:
                        continue
                    pixel = prepared[registered_idx].points[kp_registered]
                    error = _observation_error(
                        state.xyz, cameras[registered_idx], pixel, intrinsics_matrix
                    )
                    if error is None or error > max_reprojection_error_px:
                        continue
                    state.observations.append(
                        _Observation(
                            frame_idx=registered_idx,
                            keypoint_idx=kp_registered,
                            x_px=float(pixel[0]),
                            y_px=float(pixel[1]),
                            reprojection_error_px=float(error),
                        )
                    )
                    state.frames.add(registered_idx)
                    kp_to_point[(registered_idx, kp_registered)] = point_frame
                    continue
                # Neither keypoint is associated with a 3D point yet.
                if len(point_states) >= max_points:
                    continue
                pixel_frame = prepared[frame_idx].points[kp_frame]
                pixel_registered = prepared[registered_idx].points[kp_registered]
                xyz, valid, error_registered, error_frame = _triangulate_points(
                    pixel_registered.reshape(1, 2),
                    pixel_frame.reshape(1, 2),
                    cameras[registered_idx].rotation,
                    cameras[registered_idx].translation,
                    cameras[frame_idx].rotation,
                    cameras[frame_idx].translation,
                    intrinsics_matrix,
                    min_triangulation_angle_deg=min_triangulation_angle_deg,
                    max_reprojection_error_px=max_reprojection_error_px,
                )
                if not bool(valid[0]):
                    continue
                if (frame_idx, kp_frame) in kp_to_point or (
                    registered_idx,
                    kp_registered,
                ) in kp_to_point:
                    continue
                observations = [
                    _Observation(
                        frame_idx=registered_idx,
                        keypoint_idx=kp_registered,
                        x_px=float(pixel_registered[0]),
                        y_px=float(pixel_registered[1]),
                        reprojection_error_px=float(error_registered[0]),
                    ),
                    _Observation(
                        frame_idx=frame_idx,
                        keypoint_idx=kp_frame,
                        x_px=float(pixel_frame[0]),
                        y_px=float(pixel_frame[1]),
                        reprojection_error_px=float(error_frame[0]),
                    ),
                ]
                add_point(xyz[0], observations, (registered_idx, frame_idx))

    # Incremental registration: prefer PnP against existing 3D points and use
    # essential-matrix pose chaining when shared 3D points are insufficient.
    while len(cameras) < len(prepared):
        unregistered = [idx for idx in range(len(prepared)) if idx not in cameras]
        if not unregistered:
            break

        pnp_candidates: list[tuple[int, int]] = []
        gathered: dict[int, tuple[np.ndarray, np.ndarray, list[int], list[str]]] = {}
        minimum_pnp = max(6, min_inliers)
        for frame_idx in unregistered:
            correspondences = gather_correspondences(frame_idx)
            gathered[frame_idx] = correspondences
            if correspondences[0].shape[0] >= minimum_pnp:
                pnp_candidates.append((correspondences[0].shape[0], frame_idx))
        pnp_candidates.sort(key=lambda item: (-item[0], item[1]))

        registered_new = False
        for _, frame_idx in pnp_candidates:
            object_points, image_points, _, _ = gathered[frame_idx]
            pnp = _solve_pnp(
                object_points,
                image_points,
                intrinsics_matrix,
                ransac_threshold_px=ransac_threshold_px,
                min_inliers=min_inliers,
                max_reprojection_error_px=max_reprojection_error_px,
                rng_seed=rng_seed,
            )
            if pnp is None:
                continue
            rotation_new, translation_new, inlier_mask = pnp
            inlier_count = int(np.count_nonzero(inlier_mask))
            if inlier_count < min_inliers:
                continue
            cameras[frame_idx] = _CameraState(
                frame_idx, rotation_new, translation_new, inlier_count
            )
            integrate_frame(frame_idx)
            registered_new = True
            break
        if registered_new:
            continue

        # Essential-matrix pose-chaining fallback.
        chain_candidates: list[tuple[int, int, int, _PairMatches]] = []
        for frame_idx in unregistered:
            best_neighbor: tuple[int, _PairMatches] | None = None
            best_count = 0
            for registered_idx in sorted(cameras):
                oriented = _oriented_matches(pairs, frame_idx, registered_idx)
                if oriented is None:
                    continue
                idx_frame, _ = oriented
                count = int(idx_frame.shape[0])
                if count > best_count:
                    best_count = count
                    pair = pairs[
                        (frame_idx, registered_idx)
                        if frame_idx < registered_idx
                        else (registered_idx, frame_idx)
                    ]
                    best_neighbor = (registered_idx, pair)
            if best_neighbor is not None and best_count >= max(5, min_inliers):
                chain_candidates.append(
                    (best_count, frame_idx, best_neighbor[0], best_neighbor[1])
                )
        chain_candidates.sort(key=lambda item: (-item[0], item[1]))

        for _, frame_idx, registered_idx, _ in chain_candidates:
            oriented = _oriented_matches(pairs, frame_idx, registered_idx)
            if oriented is None:
                continue
            idx_frame, idx_registered = oriented
            points_registered = prepared[registered_idx].points[idx_registered]
            points_frame = prepared[frame_idx].points[idx_frame]
            estimate = _estimate_relative_pose(
                points_registered,
                points_frame,
                intrinsics_matrix,
                ransac_threshold_px=ransac_threshold_px,
                rng_seed=rng_seed,
            )
            if estimate is None:
                continue
            rotation_rel_chain, translation_rel_chain, chain_mask = estimate
            inlier_count = int(np.count_nonzero(chain_mask))
            if inlier_count < min_inliers:
                continue
            registered_camera = cameras[registered_idx]
            try:
                rotation_new, translation_new = compose_pose(
                    registered_camera.rotation,
                    registered_camera.translation,
                    rotation_rel_chain,
                    translation_rel_chain,
                )
            except ValueError:
                continue
            if not (
                np.all(np.isfinite(rotation_new))
                and np.all(np.isfinite(translation_new))
                and float(np.linalg.det(rotation_new)) > 0.5
            ):
                continue
            cameras[frame_idx] = _CameraState(
                frame_idx, rotation_new, translation_new, inlier_count
            )
            integrate_frame(frame_idx)
            registered_new = True
            break
        if not registered_new:
            break

    # Final measurement pass: recompute residuals against final poses, keep
    # only valid positive-depth observations and points seen in >= 2 frames.
    finalized_points: list[tuple[str, np.ndarray, list[tuple[int, _Observation, float]]]] = []
    for point_id, state in point_states.items():
        xyz = np.asarray(state.xyz, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(xyz)):
            continue
        kept: list[tuple[int, _Observation, float]] = []
        seen_frames: set[int] = set()
        for observation in state.observations:
            if observation.frame_idx in seen_frames:
                continue
            camera = cameras.get(observation.frame_idx)
            if camera is None:
                continue
            pixel = prepared[observation.frame_idx].points[observation.keypoint_idx]
            if not (
                math.isfinite(observation.x_px)
                and math.isfinite(observation.y_px)
                and observation.x_px >= 0.0
                and observation.y_px >= 0.0
            ):
                continue
            projected = _project_single(
                xyz, camera.rotation, camera.translation, intrinsics_matrix
            )
            if projected is None:
                continue
            x_hat, y_hat, _ = projected
            error = math.hypot(
                x_hat - float(observation.x_px),
                y_hat - float(observation.y_px),
            )
            if (
                not math.isfinite(error)
                or error > max_reprojection_error_px
                or not (math.isfinite(float(pixel[0])) and math.isfinite(float(pixel[1])))
            ):
                continue
            seen_frames.add(observation.frame_idx)
            kept.append((observation.frame_idx, observation, float(error)))
        if len(kept) < 2:
            continue
        finalized_points.append((point_id, xyz, kept))

    registered_indices = [
        frame_idx
        for frame_idx, camera in cameras.items()
        if np.all(np.isfinite(camera.rotation))
        and np.all(np.isfinite(camera.translation))
    ]
    frame_rank = {frame_idx: rank for rank, frame_idx in enumerate(registered_indices)}
    registered_frame_ids: list[str] = []
    camera_poses: list[CameraPose] = []
    for frame_idx in registered_indices:
        camera = cameras[frame_idx]
        registered_frame_ids.append(prepared[frame_idx].frame.frame_id)
        camera_poses.append(
            CameraPose(
                frame_id=prepared[frame_idx].frame.frame_id,
                rotation=[
                    [float(value) for value in row] for row in camera.rotation
                ],
                translation=(
                    float(camera.translation[0]),
                    float(camera.translation[1]),
                    float(camera.translation[2]),
                ),
                inlier_count=int(camera.inlier_count),
            )
        )

    reconstruction_points: list[ReconstructionPoint] = []
    observation_records: list[tuple[int, str, float, float, float]] = []
    for point_id, xyz, kept in finalized_points:
        reconstruction_points.append(
            ReconstructionPoint(
                point_id=point_id,
                xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
            )
        )
        for frame_idx, observation, error in kept:
            if frame_idx not in frame_rank:
                continue
            observation_records.append(
                (
                    frame_idx,
                    point_id,
                    float(observation.x_px),
                    float(observation.y_px),
                    float(error),
                )
            )
    observation_records.sort(
        key=lambda record: (frame_rank[record[0]], record[1])
    )
    observations = [
        PointObservation(
            frame_id=prepared[frame_idx].frame.frame_id,
            point_id=point_id,
            x_px=x_px,
            y_px=y_px,
            reprojection_error_px=error,
        )
        for frame_idx, point_id, x_px, y_px, error in observation_records
    ]
    observation_errors = [record[4] for record in observation_records]
    if observation_errors:
        mean_error = float(np.mean(observation_errors))
        median_error = float(np.median(observation_errors))
        if not math.isfinite(mean_error):
            mean_error = None  # type: ignore[assignment]
        if not math.isfinite(median_error):
            median_error = None  # type: ignore[assignment]
    else:
        mean_error = None
        median_error = None

    metrics = SparseReconstructionMetrics(
        registered_frames=len(camera_poses),
        point_count=len(reconstruction_points),
        observation_count=len(observations),
        mean_reprojection_error_px=mean_error,
        median_reprojection_error_px=median_error,
    )

    failure_messages: list[str] = []
    if len(camera_poses) < min_registered_frames:
        message = (
            f"Insufficient registered frames: {len(camera_poses)} < "
            f"{min_registered_frames}"
        )
        failure_messages.append(message)
        warnings.append(
            _warning("SFM_INSUFFICIENT_REGISTERED_FRAMES", message)
        )
    if len(reconstruction_points) < min_points:
        message = (
            f"Insufficient reconstructed 3D points: {len(reconstruction_points)} "
            f"< {min_points}"
        )
        failure_messages.append(message)
        warnings.append(_warning("SFM_INSUFFICIENT_POINTS", message))
    if (
        mean_error is None
        or not math.isfinite(mean_error)
        or mean_error > max_reprojection_error_px
    ):
        message = (
            "Sparse reconstruction mean reprojection error is unavailable or "
            f"exceeds threshold ({max_reprojection_error_px} px)"
        )
        failure_messages.append(message)
        warnings.append(_warning("SFM_HIGH_REPROJECTION_ERROR", message))

    available = not failure_messages
    if available and len(camera_poses) < len(prepared):
        warnings.append(
            _warning(
                "FRAMES_NOT_REGISTERED",
                f"{len(prepared) - len(camera_poses)} usable frame(s) could not "
                "be registered into the sparse reconstruction",
            )
        )

    error_message: str | None = None
    if failure_messages:
        error_message = "; ".join(failure_messages)
        if not any(
            item.code == "SFM_RECONSTRUCTION_UNAVAILABLE" for item in warnings
        ):
            warnings.append(
                _warning(
                    "SFM_RECONSTRUCTION_UNAVAILABLE",
                    error_message,
                )
            )

    return SparseReconstructionResult(
        room_id=room_id,
        available=available,
        intrinsics=intrinsics,
        registered_frame_ids=registered_frame_ids,
        cameras=camera_poses,
        points=reconstruction_points,
        observations=observations,
        metrics=metrics,
        scale_calibrated=False,
        warnings=warnings,
        error=error_message,
    )
