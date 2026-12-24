"""CPU-only visual reconstruction for RoomVision.

Public entry point: :func:`process_visual_assets`.

The service consumes keyframes produced by the video pipeline (either the
``selected_frames`` from a ``VideoProcessingResult`` or an explicit sequence of
``ExtractedFrame`` objects) and returns the shared ``VisualAssets`` contract.

Design constraints
------------------
- CPU-only and deterministic: frames are ordered by ``(timestamp_s, frame_id)``,
  OpenCV's RNG is seeded before ORB/SIFT/RANSAC work, frame matching is limited
  to deterministic adjacent pairs, and output names are fixed.
- Best-effort 2D assets only. A panorama is never a metric 3D reconstruction.
- Wall orientation is never invented: ``WallImageCandidate.wall`` is always
  ``None``.
- Expected processing failures (empty input, unreadable/corrupt images,
  low-texture scenes, insufficient overlap, homography/stitch failures and
  storage write errors) never raise. They are reported through
  ``VisualAssets.available=False`` (when no useful asset was produced) or via
  ``warnings`` on a successful result.
- Programming/input contract errors (invalid ``room_id``, invalid tuning
  parameters, or a wrongly typed ``frames`` argument) raise ``ValueError`` /
  ``TypeError`` before touching the filesystem.

``available`` is ``True`` when at least one useful asset (panorama or wall
candidate image) was written. Non-overlapping but readable, textured frames
therefore still yield wall candidates and warnings such as
``INSUFFICIENT_FRAME_OVERLAP`` / ``PANORAMA_STITCHING_FAILED`` rather than
blocking room generation.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.schemas import (
    AssetRef,
    ExtractedFrame,
    PanoramaAsset,
    VideoProcessingResult,
    VisualAssets,
    WallImageCandidate,
    WarningMessage,
)

__all__ = ["process_visual_assets"]

_STAGE = "vision"
_MAX_FEATURES = 2000
_RANSAC_REPROJ_THRESHOLD = 3.0

# Tunable defaults kept conservative for CPU/memory use.
DEFAULT_MAX_FRAMES = 12
DEFAULT_MAX_WORKING_DIMENSION = 1024
DEFAULT_MIN_TEXTURE_SCORE = 10.0
DEFAULT_MIN_FEATURES = 12
DEFAULT_MATCH_RATIO = 0.75
DEFAULT_MIN_GOOD_MATCHES = 12
DEFAULT_MIN_INLIERS = 10
DEFAULT_MIN_INLIER_RATIO = 0.25
DEFAULT_MIN_PANORAMA_SIDE = 32
DEFAULT_MAX_PANORAMA_DIMENSION = 4096
DEFAULT_MAX_PANORAMA_PIXELS = 2_500_000
DEFAULT_JPEG_QUALITY = 90


@dataclass(frozen=True)
class _PreparedFrame:
    """A decoded frame that passed texture/feature checks."""

    frame: ExtractedFrame
    image: np.ndarray
    keypoints: tuple[Any, ...]
    descriptors: np.ndarray | None
    descriptor_norm: int | None


@dataclass(frozen=True)
class _PanoramaAttempt:
    image: np.ndarray | None
    source_frame_ids: list[str]
    warnings: list[WarningMessage]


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
    max_frames: int,
    max_working_dimension: int,
    min_texture_score: float,
    min_features: int,
    match_ratio: float,
    min_good_matches: int,
    min_inliers: int,
    min_inlier_ratio: float,
    min_panorama_side: int,
    max_panorama_dimension: int,
    max_panorama_pixels: int,
    jpeg_quality: int,
) -> None:
    _require_int("max_frames", max_frames, 1)
    _require_int("max_working_dimension", max_working_dimension, 32)
    _require_float("min_texture_score", min_texture_score, minimum=0.0)
    _require_int("min_features", min_features, 4)
    _require_float(
        "match_ratio", match_ratio, minimum=0.0, maximum=1.0,
        exclusive_minimum=True, exclusive_maximum=True,
    )
    _require_int("min_good_matches", min_good_matches, 4)
    _require_int("min_inliers", min_inliers, 4)
    _require_float(
        "min_inlier_ratio", min_inlier_ratio, minimum=0.0, maximum=1.0,
        exclusive_minimum=True,
    )
    _require_int("min_panorama_side", min_panorama_side, 1)
    _require_int("max_panorama_dimension", max_panorama_dimension, 1)
    if max_panorama_dimension < min_panorama_side:
        raise ValueError("max_panorama_dimension must be >= min_panorama_side")
    _require_int("max_panorama_pixels", max_panorama_pixels, 1)
    if max_panorama_pixels < min_panorama_side * min_panorama_side:
        raise ValueError("max_panorama_pixels must be >= min_panorama_side ** 2")
    _require_int("jpeg_quality", jpeg_quality, 1)
    if jpeg_quality > 100:
        raise ValueError("jpeg_quality must be <= 100")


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
    frames: list[ExtractedFrame], max_frames: int
) -> tuple[list[ExtractedFrame], int]:
    """Deterministically cap input count, preserving timeline coverage."""

    total = len(frames)
    if total <= max_frames:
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


def _warning(code: str, message: str) -> WarningMessage:
    return WarningMessage(code=code, message=message, stage=_STAGE)


def _resolve_frame_path(storage_root: Path, relative_path: str) -> Path | None:
    """Resolve a frame path strictly inside ``storage_root``."""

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
    ):
        return None
    if image.dtype != np.uint8:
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


def _create_feature_detector() -> tuple[Any | None, int | None]:
    """Prefer SIFT when compiled into OpenCV; otherwise use ORB."""

    sift_factory = getattr(cv2, "SIFT_create", None)
    if callable(sift_factory):
        try:
            return sift_factory(nfeatures=_MAX_FEATURES), cv2.NORM_L2
        except (AttributeError, TypeError, cv2.error):
            pass
    orb_factory = getattr(cv2, "ORB_create", None)
    if callable(orb_factory):
        try:
            return orb_factory(nfeatures=_MAX_FEATURES), cv2.NORM_HAMMING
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


def _polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _normalize_homography(matrix: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        return None
    scale = float(arr[2, 2])
    if abs(scale) > 1e-9:
        arr = arr / scale
    if not np.all(np.isfinite(arr)):
        return None
    try:
        determinant = float(np.linalg.det(arr))
    except np.linalg.LinAlgError:
        return None
    if not math.isfinite(determinant) or abs(determinant) < 1e-10:
        return None
    return arr


def _validate_homography(
    matrix: Any, width: int, height: int
) -> np.ndarray | None:
    arr = _normalize_homography(matrix)
    if arr is None or width <= 0 or height <= 0:
        return None
    corners = np.array(
        [[[0.0, 0.0]], [[float(width), 0.0]],
         [[float(width), float(height)]], [[0.0, float(height)]]],
        dtype=np.float64,
    )
    try:
        warped = cv2.perspectiveTransform(corners, arr).reshape(-1, 2)
    except cv2.error:
        return None
    if not np.all(np.isfinite(warped)):
        return None
    max_dim = float(max(width, height))
    if float(np.max(np.abs(warped))) > 20.0 * max_dim:
        return None
    original_area = float(width * height)
    warped_area = _polygon_area(warped)
    if original_area <= 0.0 or warped_area <= 0.0:
        return None
    ratio = warped_area / original_area
    if not math.isfinite(ratio) or ratio < 0.05 or ratio > 20.0:
        return None
    return arr


def _match_pair(
    first: _PreparedFrame,
    second: _PreparedFrame,
    match_ratio: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    if (
        first.descriptors is None
        or second.descriptors is None
        or first.descriptor_norm is None
        or len(first.keypoints) < 2
        or len(second.keypoints) < 2
    ):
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
    if len(good) < 4:
        return None
    # Deterministic order before RANSAC.
    good.sort(key=lambda match: (match.queryIdx, match.trainIdx, match.distance))
    src = np.float32(
        [first.keypoints[match.queryIdx].pt for match in good]
    ).reshape(-1, 1, 2)
    dst = np.float32(
        [second.keypoints[match.trainIdx].pt for match in good]
    ).reshape(-1, 1, 2)
    return src, dst


def _estimate_homography(
    first: _PreparedFrame,
    second: _PreparedFrame,
    *,
    match_ratio: float,
    min_good_matches: int,
    min_inliers: int,
    min_inlier_ratio: float,
) -> tuple[np.ndarray | None, str]:
    """Return ``(homography, status)`` with status ok/insufficient/failed."""

    matched = _match_pair(first, second, match_ratio)
    if matched is None:
        return None, "insufficient"
    src, dst = matched
    good_count = int(src.shape[0])
    if good_count < min_good_matches:
        return None, "insufficient"

    try:
        cv2.setRNGSeed(0)
        homography, mask = cv2.findHomography(
            src,
            dst,
            cv2.RANSAC,
            _RANSAC_REPROJ_THRESHOLD,
        )
    except cv2.error:
        return None, "failed"
    if homography is None or mask is None:
        return None, "failed"
    height, width = first.image.shape[:2]
    valid = _validate_homography(homography, width, height)
    if valid is None:
        return None, "failed"

    inliers = int(np.count_nonzero(mask))
    if inliers < min_inliers or (inliers / float(good_count)) < min_inlier_ratio:
        return None, "insufficient"
    return valid, "ok"


def _validate_panorama_image(
    image: np.ndarray | None,
    *,
    min_side: int,
    max_dimension: int,
    max_pixels: int,
) -> bool:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        return False
    if image.dtype != np.uint8 or image.size == 0:
        return False
    height, width = int(image.shape[0]), int(image.shape[1])
    if height < min_side or width < min_side:
        return False
    if height > max_dimension or width > max_dimension:
        return False
    if height * width > max_pixels:
        return False
    return True


def _longest_run(links: dict[int, np.ndarray], count: int) -> tuple[int, int]:
    runs: list[tuple[int, int]] = []
    start = 0
    while start < count:
        end = start
        while end in links:
            end += 1
        runs.append((start, end))
        start = end + 1
    return max(runs, key=lambda run: (run[1] - run[0], -run[0]))


def _stitch_run(
    usable: list[_PreparedFrame],
    start: int,
    end: int,
    links: dict[int, np.ndarray],
    *,
    min_panorama_side: int,
    max_panorama_dimension: int,
    max_panorama_pixels: int,
) -> np.ndarray | None:
    """Warp a consecutive overlapping run onto a shared 2D canvas."""

    transforms: dict[int, np.ndarray] = {start: np.eye(3, dtype=np.float64)}
    for index in range(start + 1, end + 1):
        previous_link = links[index - 1]  # maps index-1 -> index
        try:
            inverse_link = np.linalg.inv(previous_link)
            transform = transforms[index - 1] @ inverse_link
        except np.linalg.LinAlgError:
            return None
        normalized = _normalize_homography(transform)
        if normalized is None:
            return None
        transforms[index] = normalized

    max_frame_dim = 0
    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")
    for index in range(start, end + 1):
        frame = usable[index]
        height, width = frame.image.shape[:2]
        max_frame_dim = max(max_frame_dim, width, height)
        corners = np.array(
            [[[0.0, 0.0]], [[float(width), 0.0]],
             [[float(width), float(height)]], [[0.0, float(height)]]],
            dtype=np.float64,
        )
        try:
            warped = cv2.perspectiveTransform(corners, transforms[index]).reshape(-1, 2)
        except cv2.error:
            return None
        if not np.all(np.isfinite(warped)):
            return None
        if float(np.max(np.abs(warped))) > 50.0 * max(max_frame_dim, 1):
            return None
        min_x = min(min_x, float(warped[:, 0].min()))
        min_y = min(min_y, float(warped[:, 1].min()))
        max_x = max(max_x, float(warped[:, 0].max()))
        max_y = max(max_y, float(warped[:, 1].max()))

    min_x = math.floor(min_x)
    min_y = math.floor(min_y)
    max_x = math.ceil(max_x)
    max_y = math.ceil(max_y)
    raw_width = max_x - min_x
    raw_height = max_y - min_y
    if (
        not math.isfinite(raw_width)
        or not math.isfinite(raw_height)
        or raw_width <= 0
        or raw_height <= 0
    ):
        return None

    scale = 1.0
    scale = min(scale, max_panorama_dimension / max(raw_width, raw_height))
    raw_pixels = raw_width * raw_height
    if not math.isfinite(raw_pixels) or raw_pixels <= 0:
        return None
    scale = min(scale, math.sqrt(max_panorama_pixels / raw_pixels))
    if not math.isfinite(scale) or scale <= 0.0:
        return None

    out_width = max(1, int(math.floor(raw_width * scale)))
    out_height = max(1, int(math.floor(raw_height * scale)))
    if (
        out_width < min_panorama_side
        or out_height < min_panorama_side
        or out_width > max_panorama_dimension
        or out_height > max_panorama_dimension
        or out_width * out_height > max_panorama_pixels
    ):
        return None

    base_transform = np.array(
        [
            [scale, 0.0, -float(min_x) * scale],
            [0.0, scale, -float(min_y) * scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    accumulator = np.zeros((out_height, out_width, 3), dtype=np.float32)
    weight_sum = np.zeros((out_height, out_width), dtype=np.float32)
    any_coverage = False

    for index in range(start, end + 1):
        frame = usable[index]
        height, width = frame.image.shape[:2]
        transform = base_transform @ transforms[index]
        if not np.all(np.isfinite(transform)):
            return None
        try:
            warped_image = cv2.warpPerspective(
                frame.image,
                transform,
                (out_width, out_height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            mask = cv2.warpPerspective(
                np.full((height, width), 255, dtype=np.uint8),
                transform,
                (out_width, out_height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        except cv2.error:
            return None
        weight = (mask > 0).astype(np.float32)
        if not np.any(weight):
            continue
        any_coverage = True
        accumulator += warped_image.astype(np.float32) * weight[..., None]
        weight_sum += weight

    if not any_coverage:
        return None

    covered = weight_sum > 0.0
    normalized = np.zeros_like(accumulator)
    np.divide(
        accumulator,
        weight_sum[..., None],
        out=normalized,
        where=covered[..., None],
    )
    stitched = np.clip(np.rint(normalized), 0.0, 255.0).astype(np.uint8)

    rows = np.any(covered, axis=1)
    columns = np.any(covered, axis=0)
    if not np.any(rows) or not np.any(columns):
        return None
    row_indices = np.where(rows)[0]
    column_indices = np.where(columns)[0]
    stitched = stitched[
        int(row_indices[0]) : int(row_indices[-1]) + 1,
        int(column_indices[0]) : int(column_indices[-1]) + 1,
    ]
    if not _validate_panorama_image(
        stitched,
        min_side=min_panorama_side,
        max_dimension=max_panorama_dimension,
        max_pixels=max_panorama_pixels,
    ):
        return None
    return stitched


def _attempt_panorama(
    usable: list[_PreparedFrame],
    *,
    match_ratio: float,
    min_good_matches: int,
    min_inliers: int,
    min_inlier_ratio: float,
    min_panorama_side: int,
    max_panorama_dimension: int,
    max_panorama_pixels: int,
) -> _PanoramaAttempt:
    if len(usable) < 2:
        message = (
            "At least two overlapping textured frames are required to attempt a "
            "panorama; wall candidates were still evaluated from available frames"
        )
        return _PanoramaAttempt(None, [], [_warning("INSUFFICIENT_FRAME_OVERLAP", message)])

    if all(frame.descriptors is None for frame in usable):
        message = "No feature detector was available to attempt panorama stitching"
        return _PanoramaAttempt(None, [], [_warning("PANORAMA_STITCHING_FAILED", message)])

    links: dict[int, np.ndarray] = {}
    insufficient_pairs = 0
    failed_pairs = 0
    for index in range(len(usable) - 1):
        homography, status = _estimate_homography(
            usable[index],
            usable[index + 1],
            match_ratio=match_ratio,
            min_good_matches=min_good_matches,
            min_inliers=min_inliers,
            min_inlier_ratio=min_inlier_ratio,
        )
        if status == "ok" and homography is not None:
            links[index] = homography
        elif status == "insufficient":
            insufficient_pairs += 1
        else:
            failed_pairs += 1

    warnings: list[WarningMessage] = []
    if not links:
        if insufficient_pairs or not failed_pairs:
            warnings.append(
                _warning(
                    "INSUFFICIENT_FRAME_OVERLAP",
                    "No adjacent frame pair had enough reliable matching features "
                    "to estimate overlap",
                )
            )
        if failed_pairs:
            warnings.append(
                _warning(
                    "PANORAMA_STITCHING_FAILED",
                    f"Homography estimation failed for {failed_pairs} adjacent "
                    "frame pair(s)",
                )
            )
        if not warnings:
            warnings.append(
                _warning(
                    "PANORAMA_STITCHING_FAILED",
                    "No usable overlapping frame chain was found for stitching",
                )
            )
        return _PanoramaAttempt(None, [], warnings)

    start, end = _longest_run(links, len(usable))
    run_length = end - start + 1
    if run_length < 2:
        warnings.append(
            _warning(
                "INSUFFICIENT_FRAME_OVERLAP",
                "No overlapping pair of frames was available for a panorama",
            )
        )
        return _PanoramaAttempt(None, [], warnings)

    if run_length < len(usable) or insufficient_pairs or failed_pairs:
        warnings.append(
            _warning(
                "INSUFFICIENT_FRAME_OVERLAP",
                f"Only {run_length} of {len(usable)} usable frames formed an "
                "overlapping chain; the panorama uses that subset",
            )
        )

    try:
        panorama = _stitch_run(
            usable,
            start,
            end,
            links,
            min_panorama_side=min_panorama_side,
            max_panorama_dimension=max_panorama_dimension,
            max_panorama_pixels=max_panorama_pixels,
        )
    except (cv2.error, np.linalg.LinAlgError, MemoryError, ValueError) as exc:
        warnings.append(
            _warning(
                "PANORAMA_STITCHING_FAILED",
                f"Panorama stitching raised an error: {exc}",
            )
        )
        return _PanoramaAttempt(None, [], warnings)

    if panorama is None:
        warnings.append(
            _warning(
                "PANORAMA_STITCHING_FAILED",
                "Panorama stitching produced an invalid or empty image",
            )
        )
        return _PanoramaAttempt(None, [], warnings)

    source_ids = [
        usable[index].frame.frame_id for index in range(start, end + 1)
    ]
    return _PanoramaAttempt(panorama, source_ids, warnings)


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            path.unlink()
        except OSError:
            pass


def _publish_vision_dir(staging_dir: Path, vision_dir: Path) -> None:
    """Swap a fully written staging directory into ``vision/``."""

    backup_dir: Path | None = None
    if vision_dir.exists() or vision_dir.is_symlink():
        backup_dir = vision_dir.parent / f".vision-backup-{uuid.uuid4().hex}"
        vision_dir.rename(backup_dir)
    try:
        staging_dir.rename(vision_dir)
    except OSError:
        if backup_dir is not None and backup_dir.exists():
            try:
                backup_dir.rename(vision_dir)
            except OSError:
                pass
        raise
    if backup_dir is not None:
        _remove_path(backup_dir)


def _asset_ref(room_id: str, relative_path: str) -> AssetRef:
    return AssetRef(
        relative_path=relative_path,
        url=f"/api/rooms/{room_id}/assets/{relative_path}",
    )


def _unavailable_result(
    room_id: str,
    warnings: list[WarningMessage],
    message: str,
) -> VisualAssets:
    combined = list(warnings)
    if not any(item.code == "VISUAL_ASSETS_UNAVAILABLE" for item in combined):
        combined.append(_warning("VISUAL_ASSETS_UNAVAILABLE", message))
    return VisualAssets(
        room_id=room_id,
        available=False,
        panoramas=[],
        wall_candidates=[],
        warnings=combined,
        error=message,
    )


def process_visual_assets(
    frames: Sequence[ExtractedFrame] | VideoProcessingResult,
    room_id: str,
    room_storage_dir: Path,
    *,
    max_frames: int = DEFAULT_MAX_FRAMES,
    max_working_dimension: int = DEFAULT_MAX_WORKING_DIMENSION,
    min_texture_score: float = DEFAULT_MIN_TEXTURE_SCORE,
    min_features: int = DEFAULT_MIN_FEATURES,
    match_ratio: float = DEFAULT_MATCH_RATIO,
    min_good_matches: int = DEFAULT_MIN_GOOD_MATCHES,
    min_inliers: int = DEFAULT_MIN_INLIERS,
    min_inlier_ratio: float = DEFAULT_MIN_INLIER_RATIO,
    min_panorama_side: int = DEFAULT_MIN_PANORAMA_SIDE,
    max_panorama_dimension: int = DEFAULT_MAX_PANORAMA_DIMENSION,
    max_panorama_pixels: int = DEFAULT_MAX_PANORAMA_PIXELS,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> VisualAssets:
    """Generate best-effort 2D visual assets from selected video frames.

    Parameters
    ----------
    frames:
        Either a ``VideoProcessingResult`` (its ``selected_frames`` are used)
        or an explicit sequence of ``ExtractedFrame`` objects.  Frames are
        ordered deterministically by ``(timestamp_s, frame_id)``.
    room_id:
        Safe room identifier; repeated in ``AssetRef.url``.
    room_storage_dir:
        The room's storage root (``storage/rooms/{room_id}/``).  Generated
        files are published under ``vision/`` inside it.

    Raises
    ------
    ValueError
        Invalid ``room_id`` or tuning parameters (programmer/input errors).
    TypeError
        ``frames`` is not a ``VideoProcessingResult`` or a sequence of
        ``ExtractedFrame`` objects.

    Expected processing failures never raise; they are returned as
    ``VisualAssets(available=False, ...)`` with warnings and ``error`` set, or
    as warnings alongside usable assets.
    """

    _validate_room_id(room_id)
    _validate_parameters(
        max_frames=max_frames,
        max_working_dimension=max_working_dimension,
        min_texture_score=min_texture_score,
        min_features=min_features,
        match_ratio=match_ratio,
        min_good_matches=min_good_matches,
        min_inliers=min_inliers,
        min_inlier_ratio=min_inlier_ratio,
        min_panorama_side=min_panorama_side,
        max_panorama_dimension=max_panorama_dimension,
        max_panorama_pixels=max_panorama_pixels,
        jpeg_quality=jpeg_quality,
    )
    ordered_frames = _normalize_input_frames(frames)
    storage = Path(room_storage_dir)
    warnings: list[WarningMessage] = []

    if not ordered_frames:
        return _unavailable_result(
            room_id,
            warnings,
            "No frames were provided for visual processing",
        )

    limited_frames, dropped_count = _limit_frames(ordered_frames, max_frames)
    if dropped_count:
        warnings.append(
            _warning(
                "FRAMES_LIMITED",
                f"{dropped_count} frame(s) were not processed to satisfy "
                f"max_frames={max_frames}",
            )
        )

    cv2.setRNGSeed(0)
    detector, descriptor_norm = _create_feature_detector()
    usable: list[_PreparedFrame] = []
    unreadable_ids: list[str] = []
    low_texture_ids: list[str] = []

    for frame in limited_frames:
        path = _resolve_frame_path(storage, frame.image.relative_path)
        if path is None:
            unreadable_ids.append(frame.frame_id)
            continue
        image = _load_frame_image(path, max_working_dimension)
        if image is None:
            unreadable_ids.append(frame.frame_id)
            continue
        score = _texture_score(image)
        if score < min_texture_score:
            low_texture_ids.append(frame.frame_id)
            continue
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        except cv2.error:
            unreadable_ids.append(frame.frame_id)
            continue

        keypoints: tuple[Any, ...] = ()
        descriptors: np.ndarray | None = None
        norm: int | None = None
        if detector is not None:
            keypoints, descriptors = _detect_features(detector, gray)
            if len(keypoints) < min_features or descriptors is None:
                low_texture_ids.append(frame.frame_id)
                continue
            norm = descriptor_norm
        usable.append(
            _PreparedFrame(
                frame=frame,
                image=image,
                keypoints=keypoints,
                descriptors=descriptors,
                descriptor_norm=norm,
            )
        )

    if unreadable_ids:
        warnings.append(
            _warning(
                "FRAME_IMAGE_UNREADABLE",
                f"{len(unreadable_ids)} frame image(s) could not be read and "
                f"were skipped: {', '.join(unreadable_ids[:5])}",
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

    if not usable:
        if low_texture_ids:
            message = "No usable textured frames were found for visual processing"
        elif unreadable_ids:
            message = "No readable frame images were found for visual processing"
        else:
            message = "No usable frames remained for visual processing"
        return _unavailable_result(room_id, warnings, message)

    panorama_attempt = _attempt_panorama(
        usable,
        match_ratio=match_ratio,
        min_good_matches=min_good_matches,
        min_inliers=min_inliers,
        min_inlier_ratio=min_inlier_ratio,
        min_panorama_side=min_panorama_side,
        max_panorama_dimension=max_panorama_dimension,
        max_panorama_pixels=max_panorama_pixels,
    )
    warnings.extend(panorama_attempt.warnings)

    staging_dir: Path | None = None
    try:
        storage.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(prefix=".vision-staging-", dir=storage))

        wall_candidates: list[WallImageCandidate] = []
        for index, prepared in enumerate(usable, start=1):
            candidate_id = f"wall_{index:04d}"
            filename = f"{candidate_id}.jpg"
            destination = staging_dir / filename
            written = cv2.imwrite(
                str(destination),
                prepared.image,
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
            )
            if not written:
                raise OSError(f"Failed to write wall candidate image: {filename}")
            relative_path = f"vision/{filename}"
            wall_candidates.append(
                WallImageCandidate(
                    candidate_id=candidate_id,
                    frame_id=prepared.frame.frame_id,
                    wall=None,
                    image=_asset_ref(room_id, relative_path),
                    note=(
                        "2D wall-view frame candidate from timestamp "
                        f"{prepared.frame.timestamp_s:.3f}s; wall orientation "
                        "not established"
                    ),
                )
            )

        panoramas: list[PanoramaAsset] = []
        if panorama_attempt.image is not None:
            filename = "panorama_0001.jpg"
            destination = staging_dir / filename
            written = cv2.imwrite(
                str(destination),
                panorama_attempt.image,
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
            )
            if not written:
                raise OSError(f"Failed to write panorama image: {filename}")
            height = int(panorama_attempt.image.shape[0])
            width = int(panorama_attempt.image.shape[1])
            panoramas.append(
                PanoramaAsset(
                    panorama_id="panorama_0001",
                    image=_asset_ref(room_id, f"vision/{filename}"),
                    width=width,
                    height=height,
                    source_frame_ids=list(panorama_attempt.source_frame_ids),
                )
            )

        if not panoramas and not wall_candidates:
            raise OSError("No visual assets were generated")

        _publish_vision_dir(staging_dir, storage / "vision")
        staging_dir = None
    except (OSError, cv2.error) as exc:
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)
        warnings.append(
            _warning(
                "VISUAL_ASSET_WRITE_FAILED",
                f"Could not store visual assets: {exc}",
            )
        )
        return _unavailable_result(
            room_id,
            warnings,
            f"Visual assets could not be stored: {exc}",
        )

    return VisualAssets(
        room_id=room_id,
        available=True,
        panoramas=panoramas,
        wall_candidates=wall_candidates,
        warnings=warnings,
        error=None,
    )
