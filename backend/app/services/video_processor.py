"""CPU-only video ingestion and frame extraction for RoomVision.

Public entry point: :func:`process_video`.

Design constraints:
- Never load a whole video into memory; frames are decoded sequentially and
  only sampled frames are materialized.
- Fatal failures raise :class:`VideoProcessingError` carrying a shared
  ``ErrorCode`` so the API/orchestrator can map them to HTTP errors.
- Non-fatal issues are reported as ``WarningMessage`` entries.
- Output conforms exactly to the shared ``VideoProcessingResult`` schema.
"""

from __future__ import annotations

import json
import math
import mimetypes
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.schemas import (
    AssetRef,
    ErrorCode,
    ErrorDetail,
    ExtractedFrame,
    VideoMetadata,
    VideoProcessingResult,
    WarningMessage,
)
from app.services.frame_selector import (
    DEFAULT_MAX_MEAN_ABS_DIFF,
    DEFAULT_MIN_BLUR_SCORE,
    CandidateFrame,
    compute_blur_score,
    image_signature,
    select_frames_with_stats,
)

SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".mpeg", ".mpg"}
)

_EXTENSION_CONTENT_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/x-m4v",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
}

_JPEG_QUALITY = 90
_FFPROBE_TIMEOUT_S = 15.0


class VideoProcessingError(Exception):
    """Typed fatal failure raised by the video processing service."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    def to_error_detail(self) -> ErrorDetail:
        """Convert to the shared API error contract."""

        return ErrorDetail(code=self.code, message=self.message, details=self.details)


def _positive_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def _positive_int(value: Any) -> int | None:
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _fraction_to_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if "/" in text:
        numerator_text, _, denominator_text = text.partition("/")
        numerator = _positive_float(numerator_text)
        denominator = _positive_float(denominator_text)
        if numerator is None or denominator is None:
            return None
        return _positive_float(numerator / denominator)
    return _positive_float(text)


def _fourcc_to_string(value: float) -> str | None:
    try:
        code = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if code == 0:
        return None
    chars = [chr((code >> (8 * index)) & 0xFF) for index in range(4)]
    text = "".join(char for char in chars if char.isprintable() and char != "\x00")
    return text or None


def _probe_with_ffprobe(video_path: Path) -> dict[str, Any]:
    """Best-effort metadata enrichment via ffprobe; never raises."""

    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,duration:format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_FFPROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if completed.returncode != 0 or not completed.stdout.strip():
        return {}
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {}
    streams = payload.get("streams") or []
    stream = streams[0] if streams and isinstance(streams[0], dict) else {}
    fmt = payload.get("format") if isinstance(payload.get("format"), dict) else {}

    result: dict[str, Any] = {}
    codec = stream.get("codec_name")
    if isinstance(codec, str) and codec.strip():
        result["codec"] = codec.strip()
    width = _positive_int(stream.get("width"))
    height = _positive_int(stream.get("height"))
    if width is not None:
        result["width"] = width
    if height is not None:
        result["height"] = height
    fps = _fraction_to_float(stream.get("avg_frame_rate")) or _fraction_to_float(
        stream.get("r_frame_rate")
    )
    if fps is not None:
        result["fps"] = fps
    duration = _positive_float(stream.get("duration")) or _positive_float(
        fmt.get("duration")
    )
    if duration is not None:
        result["duration_s"] = duration
    return result


def _validate_room_id(room_id: str) -> str:
    if not isinstance(room_id, str) or not room_id.strip():
        raise VideoProcessingError(
            ErrorCode.VALIDATION_ERROR, "room_id must be a non-empty string"
        )
    if (
        "/" in room_id
        or "\\" in room_id
        or "\x00" in room_id
        or room_id in {".", ".."}
        or ".." in room_id
    ):
        raise VideoProcessingError(
            ErrorCode.VALIDATION_ERROR,
            "room_id must not contain path separators or traversal segments",
        )
    return room_id


def _validate_parameters(
    *,
    frame_interval_s: float,
    max_frame_width: int,
    max_keyframes: int,
    max_video_size_mb: float,
    min_blur_score: float,
    max_mean_abs_diff: float,
) -> None:
    if not math.isfinite(frame_interval_s) or frame_interval_s <= 0:
        raise VideoProcessingError(
            ErrorCode.VALIDATION_ERROR, "frame_interval_s must be a positive number"
        )
    if not isinstance(max_frame_width, int) or max_frame_width <= 0:
        raise VideoProcessingError(
            ErrorCode.VALIDATION_ERROR, "max_frame_width must be a positive integer"
        )
    if not isinstance(max_keyframes, int) or max_keyframes <= 0:
        raise VideoProcessingError(
            ErrorCode.VALIDATION_ERROR, "max_keyframes must be a positive integer"
        )
    if not math.isfinite(max_video_size_mb) or max_video_size_mb <= 0:
        raise VideoProcessingError(
            ErrorCode.VALIDATION_ERROR, "max_video_size_mb must be a positive number"
        )
    if not math.isfinite(min_blur_score) or min_blur_score < 0:
        raise VideoProcessingError(
            ErrorCode.VALIDATION_ERROR, "min_blur_score must be non-negative"
        )
    if not math.isfinite(max_mean_abs_diff) or max_mean_abs_diff < 0:
        raise VideoProcessingError(
            ErrorCode.VALIDATION_ERROR, "max_mean_abs_diff must be non-negative"
        )


def _validate_video_file(video_path: Path, max_video_size_mb: float) -> int:
    if not video_path.exists() or not video_path.is_file():
        raise VideoProcessingError(
            ErrorCode.VIDEO_UNREADABLE,
            f"Video file does not exist: {video_path}",
            {"path": str(video_path)},
        )
    extension = video_path.suffix.lower()
    if extension not in SUPPORTED_VIDEO_EXTENSIONS:
        raise VideoProcessingError(
            ErrorCode.INVALID_VIDEO_FORMAT,
            f"Unsupported video format: {extension or '<none>'}",
            {"extension": extension, "supported": sorted(SUPPORTED_VIDEO_EXTENSIONS)},
        )
    size_bytes = video_path.stat().st_size
    if size_bytes <= 0:
        raise VideoProcessingError(
            ErrorCode.VIDEO_UNREADABLE,
            "Video file is empty",
            {"path": str(video_path), "size_bytes": size_bytes},
        )
    max_bytes = max_video_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise VideoProcessingError(
            ErrorCode.VIDEO_TOO_LARGE,
            f"Video exceeds maximum allowed size of {max_video_size_mb} MB",
            {
                "size_bytes": size_bytes,
                "max_video_size_mb": max_video_size_mb,
                "max_bytes": max_bytes,
            },
        )
    return size_bytes


def _content_type_for(video_path: Path) -> str:
    extension = video_path.suffix.lower()
    if extension in _EXTENSION_CONTENT_TYPES:
        return _EXTENSION_CONTENT_TYPES[extension]
    guessed, _ = mimetypes.guess_type(video_path.name)
    return guessed or "application/octet-stream"


def _build_target_frame_indices(
    duration_s: float, fps: float, frame_interval_s: float
) -> list[int]:
    """Deterministic sample frame indices starting at frame 0."""

    indices: set[int] = {0}
    sample_index = 1
    while True:
        timestamp = sample_index * frame_interval_s
        if timestamp >= duration_s - 1e-9:
            break
        indices.add(int(round(timestamp * fps)))
        sample_index += 1
    return sorted(indices)


def _resize_frame(frame: np.ndarray, max_dimension: int) -> np.ndarray:
    height, width = frame.shape[:2]
    longest_side = max(width, height)
    if longest_side <= max_dimension:
        return frame
    scale = max_dimension / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(
        frame, (new_width, new_height), interpolation=cv2.INTER_AREA
    )


def _extract_metadata(
    cap: cv2.VideoCapture,
    video_path: Path,
    size_bytes: int,
) -> VideoMetadata:
    cv_width = _positive_int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cv_height = _positive_int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cv_fps = _positive_float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = _positive_int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cv_codec = _fourcc_to_string(cap.get(cv2.CAP_PROP_FOURCC))

    probe = _probe_with_ffprobe(video_path)

    width = cv_width or probe.get("width")
    height = cv_height or probe.get("height")
    fps = cv_fps or probe.get("fps")
    duration = probe.get("duration_s")
    if duration is None and frame_count is not None and fps is not None:
        duration = frame_count / fps
    codec = probe.get("codec") or cv_codec

    missing = [
        name
        for name, value in (
            ("width", width),
            ("height", height),
            ("fps", fps),
            ("duration", duration),
        )
        if value is None
    ]
    if missing:
        raise VideoProcessingError(
            ErrorCode.VIDEO_UNREADABLE,
            "Could not read required video metadata: " + ", ".join(missing),
            {"missing": missing, "path": str(video_path)},
        )

    return VideoMetadata(
        filename=video_path.name,
        content_type=_content_type_for(video_path),
        size_bytes=size_bytes,
        duration_s=float(duration),
        width=int(width),
        height=int(height),
        fps=float(fps),
        codec=codec,
    )


def _replace_frames_dir(staging_dir: Path, frames_dir: Path) -> None:
    """Atomically-ish replace ``frames_dir`` with ``staging_dir``.

    The previous frames directory is moved aside as a backup, the staged
    directory is renamed into place, and only then is the backup removed.  If
    the final rename fails, the backup is restored.
    """

    backup_dir: Path | None = None
    if frames_dir.exists():
        backup_dir = frames_dir.parent / f".frames-backup-{uuid.uuid4().hex}"
        try:
            frames_dir.rename(backup_dir)
        except OSError as exc:
            raise VideoProcessingError(
                ErrorCode.VIDEO_PROCESSING_FAILED,
                f"Failed to move existing frames directory aside: {exc}",
                {"frames_dir": str(frames_dir)},
            ) from exc

    try:
        staging_dir.rename(frames_dir)
    except OSError as exc:
        if backup_dir is not None and backup_dir.exists():
            try:
                backup_dir.rename(frames_dir)
            except OSError:
                pass
        raise VideoProcessingError(
            ErrorCode.VIDEO_PROCESSING_FAILED,
            f"Failed to move staged frames into place: {exc}",
            {"frames_dir": str(frames_dir), "staging_dir": str(staging_dir)},
        ) from exc

    if backup_dir is not None:
        shutil.rmtree(backup_dir, ignore_errors=True)


def process_video(
    video_path: Path,
    room_id: str,
    room_storage_dir: Path,
    *,
    frame_interval_s: float = 1.0,
    max_frame_width: int = 1280,
    max_keyframes: int = 24,
    max_video_size_mb: float = 500.0,
    min_blur_score: float = DEFAULT_MIN_BLUR_SCORE,
    max_mean_abs_diff: float = DEFAULT_MAX_MEAN_ABS_DIFF,
) -> VideoProcessingResult:
    """Process a room walkthrough video into sampled frames and keyframes.

    Frames are staged under ``room_storage_dir`` and, only after successful
    decoding/filtering/selection, swapped into
    ``room_storage_dir/frames/frame_XXXX.jpg``.  A failed rerun therefore
    leaves any previously published ``frames/`` directory untouched.  All
    sampled frames appear in ``extracted_frames`` (per the shared schema);
    blur filtering, deduplication and keyframe limiting produce
    ``selected_frames``.

    Raises ``VideoProcessingError`` for missing/empty/unsupported/oversized/
    corrupt videos and when no usable frames remain.  Non-fatal filtering
    outcomes are returned as ``warnings``.
    """

    _validate_room_id(room_id)
    _validate_parameters(
        frame_interval_s=frame_interval_s,
        max_frame_width=max_frame_width,
        max_keyframes=max_keyframes,
        max_video_size_mb=max_video_size_mb,
        min_blur_score=min_blur_score,
        max_mean_abs_diff=max_mean_abs_diff,
    )

    path = Path(video_path)
    size_bytes = _validate_video_file(path, max_video_size_mb)
    storage_dir = Path(room_storage_dir)
    frames_dir = storage_dir / "frames"

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoProcessingError(
            ErrorCode.VIDEO_UNREADABLE,
            "OpenCV could not open the video file",
            {"path": str(path)},
        )

    staging_dir: Path | None = None
    try:
        metadata = _extract_metadata(cap, path, size_bytes)

        try:
            storage_dir.mkdir(parents=True, exist_ok=True)
            staging_dir = Path(
                tempfile.mkdtemp(prefix=".frames-staging-", dir=storage_dir)
            )
        except OSError as exc:
            raise VideoProcessingError(
                ErrorCode.VIDEO_PROCESSING_FAILED,
                f"Failed to create frame staging directory: {exc}",
                {"room_storage_dir": str(storage_dir)},
            ) from exc

        target_indices = _build_target_frame_indices(
            metadata.duration_s, metadata.fps, frame_interval_s
        )

        extracted_frames: list[ExtractedFrame] = []
        candidates: list[CandidateFrame] = []
        decode_failures = 0
        target_position = 0
        frame_index = 0

        try:
            while target_position < len(target_indices):
                if not cap.grab():
                    break
                if frame_index == target_indices[target_position]:
                    ok, frame = cap.retrieve()
                    if ok and frame is not None and frame.size > 0:
                        processed = _resize_frame(frame, max_frame_width)
                        if processed.dtype != np.uint8:
                            processed = np.clip(processed, 0, 255).astype(np.uint8)
                        height, width = processed.shape[:2]

                        frame_id = f"frame_{len(extracted_frames) + 1:04d}"
                        filename = f"{frame_id}.jpg"
                        destination = staging_dir / filename
                        written = cv2.imwrite(
                            str(destination),
                            processed,
                            [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY],
                        )
                        if not written:
                            raise VideoProcessingError(
                                ErrorCode.VIDEO_PROCESSING_FAILED,
                                f"Failed to write frame image: {destination}",
                                {"path": str(destination)},
                            )

                        blur_score = compute_blur_score(processed)
                        signature = image_signature(processed)
                        timestamp_s = min(frame_index / metadata.fps, metadata.duration_s)
                        timestamp_s = max(0.0, timestamp_s)

                        extracted_frames.append(
                            ExtractedFrame(
                                frame_id=frame_id,
                                timestamp_s=float(timestamp_s),
                                image=AssetRef(
                                    relative_path=f"frames/{filename}",
                                    url=(
                                        f"/api/rooms/{room_id}/assets/frames/{filename}"
                                    ),
                                ),
                                width=int(width),
                                height=int(height),
                                blur_score=float(blur_score),
                            )
                        )
                        candidates.append(
                            CandidateFrame(
                                frame_id=frame_id,
                                timestamp_s=float(timestamp_s),
                                width=int(width),
                                height=int(height),
                                blur_score=float(blur_score),
                                signature=signature,
                            )
                        )
                    else:
                        decode_failures += 1
                    target_position += 1
                frame_index += 1
        except cv2.error as exc:
            raise VideoProcessingError(
                ErrorCode.VIDEO_UNREADABLE,
                f"OpenCV failed while decoding video: {exc}",
                {"path": str(path)},
            ) from exc

        if not extracted_frames:
            raise VideoProcessingError(
                ErrorCode.VIDEO_UNREADABLE,
                "No frames could be decoded from the video",
                {"path": str(path)},
            )

        stats = select_frames_with_stats(
            candidates,
            min_blur_score=min_blur_score,
            max_mean_abs_diff=max_mean_abs_diff,
            max_keyframes=max_keyframes,
        )
        if not stats.selected:
            raise VideoProcessingError(
                ErrorCode.NO_USABLE_FRAMES,
                "No usable frames remained after blur and duplicate filtering",
                {
                    "sampled_frames": len(extracted_frames),
                    "min_blur_score": min_blur_score,
                },
            )

        warnings: list[WarningMessage] = []
        if decode_failures:
            warnings.append(
                WarningMessage(
                    code="FRAME_DECODE_FAILURES",
                    message=f"{decode_failures} sampled frame(s) could not be decoded",
                    stage="video",
                )
            )
        if len(extracted_frames) == 1:
            warnings.append(
                WarningMessage(
                    code="SHORT_VIDEO",
                    message="Video is short; only one frame was sampled",
                    stage="video",
                )
            )
        if stats.blurry_removed:
            warnings.append(
                WarningMessage(
                    code="BLURRY_FRAMES_FILTERED",
                    message=(
                        f"{stats.blurry_removed} blurry frame(s) excluded from keyframes"
                    ),
                    stage="video",
                )
            )
        if stats.duplicates_removed:
            warnings.append(
                WarningMessage(
                    code="NEAR_DUPLICATE_FRAMES_REMOVED",
                    message=(
                        f"{stats.duplicates_removed} near-duplicate frame(s) removed"
                    ),
                    stage="video",
                )
            )
        if stats.truncated:
            warnings.append(
                WarningMessage(
                    code="KEYFRAMES_TRUNCATED",
                    message=(
                        f"{stats.truncated} frame(s) dropped to satisfy "
                        f"max_keyframes={max_keyframes}"
                    ),
                    stage="video",
                )
            )

        frames_by_id = {frame.frame_id: frame for frame in extracted_frames}
        selected_frames = [
            frames_by_id[candidate.frame_id] for candidate in stats.selected
        ]

        result = VideoProcessingResult(
            room_id=room_id,
            video=metadata,
            extracted_frames=extracted_frames,
            selected_frames=selected_frames,
            warnings=warnings,
        )

        _replace_frames_dir(staging_dir, frames_dir)
        staging_dir = None
        return result
    except Exception:
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    finally:
        cap.release()
