"""Tests for the RoomVision video processing pipeline (synthetic videos only)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas import ErrorCode, VideoProcessingResult  # noqa: E402
from app.services.frame_selector import (  # noqa: E402
    CandidateFrame,
    compute_blur_score,
    filter_blurry_frames,
    image_signature,
    remove_near_duplicates,
    select_keyframes,
)
from app.services.video_processor import (  # noqa: E402
    VideoProcessingError,
    process_video,
)


# ---------------------------------------------------------------------------
# Synthetic video helpers
# ---------------------------------------------------------------------------
def sharp_frame(size: tuple[int, int] = (320, 240), offset: int = 0) -> np.ndarray:
    """High-frequency checkerboard with a moving marker (high Laplacian variance)."""

    height, width = size[1], size[0]
    y, x = np.indices((height, width))
    pattern = np.where(((x // 4 + y // 4 + offset) % 2) == 0, 255, 0).astype(np.uint8)
    frame = cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)
    marker_x = 20 + (offset * 13) % max(1, width - 40)
    cv2.rectangle(frame, (marker_x, 80), (marker_x + 30, 130), (0, 0, 255), -1)
    return frame


def moving_frame(
    size: tuple[int, int] = (320, 240), index: int = 0
) -> np.ndarray:
    """Distinct sharp frames so every sampled frame is unique."""

    frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    # Background stripes guarantee high texture.
    y, x = np.indices((size[1], size[0]))
    stripes = np.where(((x // 6 + y // 6 + index) % 2) == 0, 60, 20).astype(np.uint8)
    frame[:, :, 0] = stripes
    frame[:, :, 1] = stripes
    frame[:, :, 2] = stripes
    cx = 30 + (index * 9) % (size[0] - 60)
    cy = 30 + (index * 7) % (size[1] - 60)
    cv2.rectangle(frame, (cx, cy), (cx + 35, cy + 35), (255, 255, 255), -1)
    cv2.circle(frame, (cx + 5, cy + 5), 8, (0, 0, 255), -1)
    return frame


def solid_frame(
    value: int = 128, size: tuple[int, int] = (320, 240)
) -> np.ndarray:
    return np.full((size[1], size[0], 3), value, dtype=np.uint8)


def write_video(
    path: Path,
    frame_factory,
    *,
    fps: float = 10.0,
    duration_s: float = 4.0,
    size: tuple[int, int] = (320, 240),
    codec: str = "MJPG",
) -> Path:
    frame_count = max(1, int(round(duration_s * fps)))
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*codec),
        fps,
        size,
    )
    assert writer.isOpened(), f"Could not open VideoWriter for codec {codec}"
    try:
        for index in range(frame_count):
            writer.write(frame_factory(index))
    finally:
        writer.release()
    assert path.exists() and path.stat().st_size > 0
    return path


def make_moving_video(
    path: Path, *, fps: float = 10.0, duration_s: float = 4.0
) -> Path:
    return write_video(
        path,
        lambda index: moving_frame(index=index),
        fps=fps,
        duration_s=duration_s,
    )


# ---------------------------------------------------------------------------
# Frame selector unit tests
# ---------------------------------------------------------------------------

def test_compute_blur_score_prefers_sharp_frames() -> None:
    sharp = sharp_frame()
    blurry = cv2.GaussianBlur(sharp, (31, 31), 0)
    blank = solid_frame()

    sharp_score = compute_blur_score(sharp)
    blurry_score = compute_blur_score(blurry)
    blank_score = compute_blur_score(blank)

    assert sharp_score > 1000.0
    assert blurry_score < sharp_score
    assert blank_score == pytest.approx(0.0)
    assert compute_blur_score(np.zeros((0, 0, 3), dtype=np.uint8)) == 0.0


def test_image_signature_detects_near_duplicates() -> None:
    a = sharp_frame()
    b = sharp_frame()
    slight = cv2.add(a, 1)
    different = moving_frame(index=5)

    sig_a = image_signature(a)
    assert sig_a.shape == (32, 32)
    assert np.allclose(sig_a, image_signature(b))

    def mean_diff(left: np.ndarray, right: np.ndarray) -> float:
        return float(np.mean(np.abs(left - right)))

    assert mean_diff(sig_a, image_signature(slight)) <= 0.02
    assert mean_diff(sig_a, image_signature(different)) > 0.02


def test_filter_blurry_and_remove_near_duplicates() -> None:
    sharp_a = sharp_frame()
    sharp_b = sharp_frame()
    distinct = moving_frame(index=3)

    frames = [
        CandidateFrame("f1", 0.0, 320, 240, 5000.0, image_signature(sharp_a)),
        CandidateFrame("f2", 1.0, 320, 240, 0.0, image_signature(solid_frame())),
        CandidateFrame("f3", 2.0, 320, 240, 4500.0, image_signature(sharp_b)),
        CandidateFrame("f4", 3.0, 320, 240, 4800.0, image_signature(distinct)),
    ]

    non_blurry = filter_blurry_frames(frames, min_blur_score=10.0)
    assert [frame.frame_id for frame in non_blurry] == ["f1", "f3", "f4"]

    deduped = remove_near_duplicates(non_blurry, max_mean_abs_diff=0.02)
    assert [frame.frame_id for frame in deduped] == ["f1", "f4"]


def test_select_keyframes_is_bounded_and_deterministic() -> None:
    signatures = [image_signature(moving_frame(index=i)) for i in range(5)]
    frames = [
        CandidateFrame("f1", 0.0, 320, 240, 100.0, signatures[0]),
        CandidateFrame("f2", 1.0, 320, 240, 400.0, signatures[1]),
        CandidateFrame("f3", 2.0, 320, 240, 300.0, signatures[2]),
        CandidateFrame("f4", 3.0, 320, 240, 200.0, signatures[3]),
        CandidateFrame("f5", 4.0, 320, 240, 50.0, signatures[4]),
    ]

    first = select_keyframes(frames, max_keyframes=2)
    second = select_keyframes(list(reversed(frames)), max_keyframes=2)
    assert [frame.frame_id for frame in first] == [frame.frame_id for frame in second]
    assert len(first) == 2
    # Bucket 1: f1/f2/f3 -> f2 (sharpest). Bucket 2: f4/f5 -> f4.
    assert [frame.frame_id for frame in first] == ["f2", "f4"]

    all_frames = select_keyframes(frames, max_keyframes=10)
    assert [frame.frame_id for frame in all_frames] == [
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
    ]
    with pytest.raises(ValueError):
        select_keyframes(frames, max_keyframes=0)


# ---------------------------------------------------------------------------
# Video processor integration tests (synthetic videos)
# ---------------------------------------------------------------------------


def test_process_valid_video(tmp_path: Path) -> None:
    video = make_moving_video(tmp_path / "walkthrough.avi", duration_s=4.0)
    room_dir = tmp_path / "rooms" / "room-1"

    result = process_video(
        video,
        "room-1",
        room_dir,
        frame_interval_s=1.0,
        max_frame_width=320,
        max_keyframes=24,
    )

    assert isinstance(result, VideoProcessingResult)
    assert result.room_id == "room-1"
    assert result.video.filename == "walkthrough.avi"
    assert result.video.content_type == "video/x-msvideo"
    assert result.video.size_bytes == video.stat().st_size
    assert result.video.width == 320
    assert result.video.height == 240
    assert result.video.duration_s == pytest.approx(4.0, abs=0.2)
    assert result.video.fps == pytest.approx(10.0, abs=0.01)
    assert result.video.codec

    assert len(result.extracted_frames) == 4
    timestamps = [frame.timestamp_s for frame in result.extracted_frames]
    assert timestamps == sorted(timestamps)
    assert timestamps[0] == pytest.approx(0.0, abs=1e-6)
    assert timestamps[1] == pytest.approx(1.0, abs=0.05)

    extracted_ids = {frame.frame_id for frame in result.extracted_frames}
    assert len(result.selected_frames) >= 1
    assert len(result.selected_frames) <= 24
    assert {frame.frame_id for frame in result.selected_frames}.issubset(extracted_ids)
    # Every moving frame is distinct, so selection preserves all candidates.
    assert len(result.selected_frames) == 4

    for frame in result.extracted_frames:
        filename = Path(frame.image.relative_path).name
        assert frame.image.relative_path == f"frames/{filename}"
        assert frame.image.url == f"/api/rooms/room-1/assets/frames/{filename}"
        assert (room_dir / frame.image.relative_path).is_file()
        assert frame.width == 320
        assert frame.height == 240
        assert frame.blur_score >= 0


def test_process_video_resizes_preserving_aspect_ratio(tmp_path: Path) -> None:
    video = write_video(
        tmp_path / "large.avi",
        lambda index: moving_frame(size=(640, 360), index=index),
        fps=10.0,
        duration_s=2.0,
        size=(640, 360),
    )
    room_dir = tmp_path / "room"

    result = process_video(
        video,
        "room",
        room_dir,
        frame_interval_s=1.0,
        max_frame_width=320,
    )

    assert result.video.width == 640
    assert result.video.height == 360
    for frame in result.extracted_frames:
        assert max(frame.width, frame.height) == 320
        assert frame.width == 320
        assert frame.height == 180
        stored = cv2.imread(str(room_dir / frame.image.relative_path))
        assert stored is not None
        assert stored.shape[1] == 320
        assert stored.shape[0] == 180


def test_blurry_frames_filtered_from_keyframes(tmp_path: Path) -> None:
    def factory(index: int) -> np.ndarray:
        # 10 fps: each second has 10 frames. Seconds 0 and 2 sharp, 1 and 3 flat.
        second = index // 10
        if second in (0, 2):
            return moving_frame(index=second * 5)
        return solid_frame(128)

    video = write_video(
        tmp_path / "mixed_blur.avi", factory, fps=10.0, duration_s=4.0
    )
    room_dir = tmp_path / "room"

    result = process_video(
        video,
        "room",
        room_dir,
        frame_interval_s=1.0,
        min_blur_score=10.0,
    )

    assert len(result.extracted_frames) == 4
    blurry = [f for f in result.extracted_frames if f.blur_score < 10.0]
    sharp = [f for f in result.extracted_frames if f.blur_score >= 10.0]
    assert len(blurry) == 2
    assert len(sharp) == 2

    selected_timestamps = [round(f.timestamp_s) for f in result.selected_frames]
    assert selected_timestamps == [0, 2]
    assert all(
        f.frame_id in {s.frame_id for s in sharp} for f in result.selected_frames
    )
    warning_codes = {warning.code for warning in result.warnings}
    assert "BLURRY_FRAMES_FILTERED" in warning_codes
    assert all(warning.stage == "video" for warning in result.warnings)


def test_all_blurry_video_raises_no_usable_frames(tmp_path: Path) -> None:
    video = write_video(
        tmp_path / "blank.avi",
        lambda index: solid_frame(128),
        fps=10.0,
        duration_s=2.0,
    )
    room_dir = tmp_path / "room"

    with pytest.raises(VideoProcessingError) as exc_info:
        process_video(video, "room", room_dir, frame_interval_s=1.0)

    error = exc_info.value
    assert error.code == ErrorCode.NO_USABLE_FRAMES
    assert error.to_error_detail().code == ErrorCode.NO_USABLE_FRAMES
    # Frames created during the failed attempt are cleaned up.
    frames_dir = room_dir / "frames"
    assert not list(frames_dir.glob("frame_*.jpg"))


def test_short_video_yields_single_frame(tmp_path: Path) -> None:
    video = write_video(
        tmp_path / "short.avi",
        lambda index: sharp_frame(offset=index),
        fps=10.0,
        duration_s=0.4,
    )
    room_dir = tmp_path / "room"

    result = process_video(
        video,
        "room",
        room_dir,
        frame_interval_s=2.0,
        max_keyframes=24,
    )

    assert len(result.extracted_frames) == 1
    assert len(result.selected_frames) == 1
    assert result.selected_frames[0].timestamp_s == pytest.approx(0.0)
    assert "SHORT_VIDEO" in {warning.code for warning in result.warnings}


def test_static_video_deduplicates_near_duplicates(tmp_path: Path) -> None:
    video = write_video(
        tmp_path / "static.avi",
        lambda index: sharp_frame(offset=0),
        fps=10.0,
        duration_s=4.0,
    )
    room_dir = tmp_path / "room"

    result = process_video(
        video,
        "room",
        room_dir,
        frame_interval_s=1.0,
        max_frame_width=320,
    )

    assert len(result.extracted_frames) == 4
    assert len(result.selected_frames) == 1
    assert "NEAR_DUPLICATE_FRAMES_REMOVED" in {
        warning.code for warning in result.warnings
    }
    assert all(frame.blur_score >= 10.0 for frame in result.extracted_frames)


def test_keyframes_limited_and_deterministic(tmp_path: Path) -> None:
    video = make_moving_video(tmp_path / "five.avi", fps=10.0, duration_s=5.0)

    first = process_video(
        video,
        "room-a",
        tmp_path / "room-a",
        frame_interval_s=1.0,
        max_keyframes=2,
    )
    second = process_video(
        video,
        "room-a",
        tmp_path / "room-a-second",
        frame_interval_s=1.0,
        max_keyframes=2,
    )

    assert len(first.extracted_frames) == 5
    assert len(first.selected_frames) == 2
    assert "KEYFRAMES_TRUNCATED" in {warning.code for warning in first.warnings}

    assert [f.frame_id for f in first.extracted_frames] == [
        f.frame_id for f in second.extracted_frames
    ]
    assert [f.timestamp_s for f in first.extracted_frames] == pytest.approx(
        [f.timestamp_s for f in second.extracted_frames]
    )
    assert [f.blur_score for f in first.extracted_frames] == pytest.approx(
        [f.blur_score for f in second.extracted_frames]
    )
    assert [f.frame_id for f in first.selected_frames] == [
        f.frame_id for f in second.selected_frames
    ]
    assert [f.timestamp_s for f in first.selected_frames] == pytest.approx(
        [f.timestamp_s for f in second.selected_frames]
    )
    assert [f.timestamp_s for f in first.selected_frames] == sorted(
        f.timestamp_s for f in first.selected_frames
    )


def test_missing_video_file_fails_gracefully(tmp_path: Path) -> None:
    with pytest.raises(VideoProcessingError) as exc_info:
        process_video(tmp_path / "does_not_exist.mp4", "room", tmp_path / "room")

    assert exc_info.value.code == ErrorCode.VIDEO_UNREADABLE


def test_empty_video_file_fails_gracefully(tmp_path: Path) -> None:
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")

    with pytest.raises(VideoProcessingError) as exc_info:
        process_video(empty, "room", tmp_path / "room")

    assert exc_info.value.code == ErrorCode.VIDEO_UNREADABLE


def test_corrupt_video_fails_gracefully(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real video file" * 100)

    with pytest.raises(VideoProcessingError) as exc_info:
        process_video(corrupt, "room", tmp_path / "room")

    assert exc_info.value.code == ErrorCode.VIDEO_UNREADABLE


def test_unsupported_video_format_rejected(tmp_path: Path) -> None:
    text_file = tmp_path / "video.txt"
    text_file.write_text("hello")

    with pytest.raises(VideoProcessingError) as exc_info:
        process_video(text_file, "room", tmp_path / "room")

    assert exc_info.value.code == ErrorCode.INVALID_VIDEO_FORMAT


def test_video_too_large_rejected(tmp_path: Path) -> None:
    video = make_moving_video(tmp_path / "big.avi", fps=10.0, duration_s=2.0)

    with pytest.raises(VideoProcessingError) as exc_info:
        process_video(
            video,
            "room",
            tmp_path / "room",
            max_video_size_mb=0.000001,
        )

    assert exc_info.value.code == ErrorCode.VIDEO_TOO_LARGE


def test_invalid_configuration_rejected(tmp_path: Path) -> None:
    video = make_moving_video(tmp_path / "ok.avi", fps=10.0, duration_s=1.0)
    room_dir = tmp_path / "room"

    for kwargs in (
        {"frame_interval_s": 0.0},
        {"max_frame_width": 0},
        {"max_keyframes": 0},
        {"max_video_size_mb": 0.0},
    ):
        with pytest.raises(VideoProcessingError) as exc_info:
            process_video(video, "room", room_dir, **kwargs)
        assert exc_info.value.code == ErrorCode.VALIDATION_ERROR

    with pytest.raises(VideoProcessingError) as exc_info:
        process_video(video, "../escape", room_dir)
    assert exc_info.value.code == ErrorCode.VALIDATION_ERROR


def test_failed_rerun_keeps_previous_frames(tmp_path: Path) -> None:
    room_dir = tmp_path / "room"
    good = make_moving_video(tmp_path / "good.avi", duration_s=2.0)
    process_video(good, "room", room_dir)

    blank = write_video(tmp_path / "blank.avi", lambda i: solid_frame(), duration_s=2.0)
    with pytest.raises(VideoProcessingError):
        process_video(blank, "room", room_dir)

    assert len(list((room_dir / "frames").glob("frame_*.jpg"))) == 2