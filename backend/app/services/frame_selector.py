"""Frame quality and keyframe selection helpers for RoomVision.

This module is intentionally free of filesystem and Pydantic concerns so it can
be unit-tested with synthetic images.  It works on small frame signatures and
metadata, never on full video buffers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

DEFAULT_MIN_BLUR_SCORE = 10.0
DEFAULT_MAX_MEAN_ABS_DIFF = 0.02
SIGNATURE_SIZE = 32


@dataclass(frozen=True)
class CandidateFrame:
    """Quality metadata for a single sampled frame.

    ``signature`` is a small grayscale image representation used for duplicate
    detection; the full-resolution image does not need to stay in memory.
    """

    frame_id: str
    timestamp_s: float
    width: int
    height: int
    blur_score: float
    signature: np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True)
class SelectionStats:
    """Result of running the full filtering pipeline."""

    selected: list[CandidateFrame]
    blurry_removed: int
    duplicates_removed: int
    truncated: int


def compute_blur_score(image: np.ndarray) -> float:
    """Return the variance of the Laplacian; higher means sharper.

    Accepts a BGR/RGB or grayscale numpy image.  Returns ``0.0`` for empty or
    invalid inputs rather than raising, so callers can classify them as
    unusable frames.
    """

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return 0.0
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        if image.shape[2] == 1:
            gray = image[:, :, 0]
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        return 0.0
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    value = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if not math.isfinite(value) or value < 0.0:
        return 0.0
    return value


def image_signature(image: np.ndarray) -> np.ndarray:
    """Build a deterministic, resolution-independent 32x32 grayscale signature."""

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return np.zeros((SIGNATURE_SIZE, SIGNATURE_SIZE), dtype=np.float32)
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        if image.shape[2] == 1:
            gray = image[:, :, 0]
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        return np.zeros((SIGNATURE_SIZE, SIGNATURE_SIZE), dtype=np.float32)
    resized = cv2.resize(
        gray, (SIGNATURE_SIZE, SIGNATURE_SIZE), interpolation=cv2.INTER_AREA
    )
    return (resized.astype(np.float32) / 255.0).copy()


def is_near_duplicate(
    signature_a: np.ndarray,
    signature_b: np.ndarray,
    *,
    max_mean_abs_diff: float = DEFAULT_MAX_MEAN_ABS_DIFF,
) -> bool:
    """Compare two signatures using mean absolute difference in [0, 1]."""

    if signature_a is None or signature_b is None:
        return False
    if signature_a.shape != signature_b.shape:
        return False
    diff = float(np.mean(np.abs(signature_a.astype(np.float32) - signature_b.astype(np.float32))))
    return diff <= max_mean_abs_diff


def filter_blurry_frames(
    frames: Sequence[CandidateFrame],
    min_blur_score: float = DEFAULT_MIN_BLUR_SCORE,
) -> list[CandidateFrame]:
    """Keep frames whose Laplacian variance meets the minimum threshold."""

    return [frame for frame in frames if frame.blur_score >= min_blur_score]


def remove_near_duplicates(
    frames: Sequence[CandidateFrame],
    *,
    max_mean_abs_diff: float = DEFAULT_MAX_MEAN_ABS_DIFF,
) -> list[CandidateFrame]:
    """Deterministically drop frames nearly identical to the last kept frame.

    Input order is normalized by timestamp (then frame id) so results do not
    depend on sampling/callback ordering.
    """

    ordered = sorted(frames, key=lambda frame: (frame.timestamp_s, frame.frame_id))
    kept: list[CandidateFrame] = []
    for frame in ordered:
        if kept and is_near_duplicate(
            kept[-1].signature,
            frame.signature,
            max_mean_abs_diff=max_mean_abs_diff,
        ):
            continue
        kept.append(frame)
    return kept


def select_keyframes(
    frames: Sequence[CandidateFrame],
    max_keyframes: int,
) -> list[CandidateFrame]:
    """Select at most ``max_keyframes`` frames covering the timeline.

    If more candidates than slots exist, the timeline is split into
    ``max_keyframes`` equal index buckets and the sharpest frame in each bucket
    is chosen (ties resolved by earliest timestamp, then frame id).  The result
    is returned in timestamp order and is fully deterministic.
    """

    if max_keyframes <= 0:
        raise ValueError("max_keyframes must be positive")
    ordered = sorted(frames, key=lambda frame: (frame.timestamp_s, frame.frame_id))
    if len(ordered) <= max_keyframes:
        return ordered

    buckets: list[list[CandidateFrame]] = [[] for _ in range(max_keyframes)]
    total = len(ordered)
    for index, frame in enumerate(ordered):
        bucket_index = min(index * max_keyframes // total, max_keyframes - 1)
        buckets[bucket_index].append(frame)

    selected: list[CandidateFrame] = []
    for bucket in buckets:
        if not bucket:
            continue
        # Highest blur first; earliest timestamp, then frame_id break ties.
        best = min(
            bucket,
            key=lambda frame: (-frame.blur_score, frame.timestamp_s, frame.frame_id),
        )
        selected.append(best)
    selected.sort(key=lambda frame: (frame.timestamp_s, frame.frame_id))
    return selected


def select_frames_with_stats(
    frames: Sequence[CandidateFrame],
    *,
    min_blur_score: float = DEFAULT_MIN_BLUR_SCORE,
    max_mean_abs_diff: float = DEFAULT_MAX_MEAN_ABS_DIFF,
    max_keyframes: int = 24,
) -> SelectionStats:
    """Run blur filtering, deduplication and keyframe selection with counts."""

    after_blur = filter_blurry_frames(frames, min_blur_score)
    after_dedup = remove_near_duplicates(
        after_blur, max_mean_abs_diff=max_mean_abs_diff
    )
    selected = select_keyframes(after_dedup, max_keyframes)
    return SelectionStats(
        selected=selected,
        blurry_removed=len(frames) - len(after_blur),
        duplicates_removed=len(after_blur) - len(after_dedup),
        truncated=len(after_dedup) - len(selected),
    )


def select_frames(
    frames: Sequence[CandidateFrame],
    *,
    min_blur_score: float = DEFAULT_MIN_BLUR_SCORE,
    max_mean_abs_diff: float = DEFAULT_MAX_MEAN_ABS_DIFF,
    max_keyframes: int = 24,
) -> list[CandidateFrame]:
    """Convenience wrapper returning just the selected keyframes."""

    return select_frames_with_stats(
        frames,
        min_blur_score=min_blur_score,
        max_mean_abs_diff=max_mean_abs_diff,
        max_keyframes=max_keyframes,
    ).selected
