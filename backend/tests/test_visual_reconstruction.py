"""Tests for the RoomVision visual reconstruction service (synthetic frames only)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas import (  # noqa: E402
    AssetRef,
    ExtractedFrame,
    VideoMetadata,
    VideoProcessingResult,
    VisualAssets,
)
from app.services import visual_reconstruction  # noqa: E402
from app.services.visual_reconstruction import process_visual_assets  # noqa: E402

ROOM_ID = "room-123"
FRAME_WIDTH = 320
FRAME_HEIGHT = 240


# ---------------------------------------------------------------------------
# Synthetic image helpers
# ---------------------------------------------------------------------------
def textured_scene(width: int, height: int, seed: int = 0) -> np.ndarray:
    """High-texture BGR canvas with deterministic noise and geometric shapes."""

    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 0.8)
    for index in range(40):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        color = tuple(int(channel) for channel in rng.integers(0, 256, 3))
        if index % 2 == 0:
            x2 = min(width - 1, x + int(rng.integers(10, 60)))
            y2 = min(height - 1, y + int(rng.integers(10, 60)))
            cv2.rectangle(base, (x, y), (x2, y2), color, -1)
        else:
            cv2.circle(base, (x, y), int(rng.integers(5, 25)), color, -1)
    return base


def blank_frame(value: int = 128) -> np.ndarray:
    return np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), value, dtype=np.uint8)


def extracted_frame(
    frame_id: str,
    timestamp_s: float,
    relative_path: str,
    *,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    blur_score: float = 100.0,
) -> ExtractedFrame:
    return ExtractedFrame(
        frame_id=frame_id,
        timestamp_s=timestamp_s,
        image=AssetRef(
            relative_path=relative_path,
            url=f"/api/rooms/{ROOM_ID}/assets/{relative_path}",
        ),
        width=width,
        height=height,
        blur_score=blur_score,
    )


def save_frame(
    storage_dir: Path,
    frame_id: str,
    image: np.ndarray,
    timestamp_s: float = 0.0,
) -> ExtractedFrame:
    frames_dir = storage_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{frame_id}.jpg"
    destination = frames_dir / filename
    assert cv2.imwrite(str(destination), image)
    return extracted_frame(
        frame_id,
        timestamp_s,
        f"frames/{filename}",
        width=int(image.shape[1]),
        height=int(image.shape[0]),
    )


def overlapping_frames(
    storage_dir: Path,
    *,
    offsets: tuple[int, ...] = (0, 180, 360),
    scene_seed: int = 7,
    timestamps: tuple[float, ...] | None = None,
) -> list[ExtractedFrame]:
    scene = textured_scene(offsets[-1] + FRAME_WIDTH, FRAME_HEIGHT + 80, seed=scene_seed)
    if timestamps is None:
        timestamps = tuple(float(index) for index in range(len(offsets)))
    frames: list[ExtractedFrame] = []
    for index, offset in enumerate(offsets):
        crop = scene[40 : 40 + FRAME_HEIGHT, offset : offset + FRAME_WIDTH].copy()
        frames.append(
            save_frame(
                storage_dir,
                f"frame_{index + 1:04d}",
                crop,
                timestamps[index],
            )
        )
    return frames


def make_video_result(
    selected_frames: list[ExtractedFrame],
    extracted_frames: list[ExtractedFrame] | None = None,
) -> VideoProcessingResult:
    metadata = VideoMetadata(
        filename="room.mp4",
        content_type="video/mp4",
        size_bytes=1024,
        duration_s=4.0,
        width=FRAME_WIDTH,
        height=FRAME_HEIGHT,
        fps=10.0,
        codec="mp4v",
    )
    return VideoProcessingResult(
        room_id=ROOM_ID,
        video=metadata,
        extracted_frames=extracted_frames if extracted_frames is not None else [],
        selected_frames=selected_frames,
    )


def assert_valid_schema(result: VisualAssets) -> None:
    validated = VisualAssets.model_validate(result.model_dump())
    assert validated == result
    result.model_dump(mode="json")


def assert_valid_asset_ref(storage_dir: Path, asset: AssetRef, *, expected_file: bool = True) -> None:
    assert asset.relative_path
    assert not Path(asset.relative_path).is_absolute()
    assert ".." not in Path(asset.relative_path).parts
    assert asset.relative_path.startswith("vision/")
    assert asset.url == f"/api/rooms/{ROOM_ID}/assets/{asset.relative_path}"
    if expected_file:
        file_path = storage_dir / asset.relative_path
        assert file_path.is_file()
        assert file_path.stat().st_size > 0
        loaded = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
        assert loaded is not None and loaded.size > 0


def warning_codes(result: VisualAssets) -> list[str]:
    return [warning.code for warning in result.warnings]


def assert_warnings_are_vision_scoped(result: VisualAssets) -> None:
    for warning in result.warnings:
        assert warning.stage == "vision"
        assert warning.code
        assert warning.message


# ---------------------------------------------------------------------------
# Success and determinism
# ---------------------------------------------------------------------------
def test_multi_frame_panorama_and_wall_candidates_are_deterministic(tmp_path: Path) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    frames = overlapping_frames(storage)

    result = process_visual_assets(frames, ROOM_ID, storage)

    assert isinstance(result, VisualAssets)
    assert_valid_schema(result)
    assert result.room_id == ROOM_ID
    assert result.available is True
    assert result.error is None
    assert_warnings_are_vision_scoped(result)

    assert len(result.panoramas) == 1
    panorama = result.panoramas[0]
    assert panorama.panorama_id == "panorama_0001"
    assert panorama.source_frame_ids == ["frame_0001", "frame_0002", "frame_0003"]
    assert panorama.width > FRAME_WIDTH
    assert panorama.height >= 32
    assert_valid_asset_ref(storage, panorama.image)
    loaded_panorama = cv2.imread(str(storage / panorama.image.relative_path))
    assert loaded_panorama.shape[1] == panorama.width
    assert loaded_panorama.shape[0] == panorama.height
    assert float(loaded_panorama.std()) > 0.0

    assert len(result.wall_candidates) == len(frames)
    candidate_ids = [candidate.candidate_id for candidate in result.wall_candidates]
    assert candidate_ids == ["wall_0001", "wall_0002", "wall_0003"]
    assert [candidate.frame_id for candidate in result.wall_candidates] == [
        "frame_0001",
        "frame_0002",
        "frame_0003",
    ]
    for candidate in result.wall_candidates:
        assert candidate.wall is None
        assert candidate.note
        assert_valid_asset_ref(storage, candidate.image)
    # No path traversal or absolute filesystem paths leak into asset references.
    for asset in [panorama.image, *(c.image for c in result.wall_candidates)]:
        assert str(storage) not in asset.relative_path
        assert str(storage) not in asset.url
        assert asset.url.startswith(f"/api/rooms/{ROOM_ID}/assets/vision/")

    # Deterministic rerun into a fresh storage produces equivalent pixels/names.
    second_storage = tmp_path / "storage2" / "rooms" / ROOM_ID
    second_frames = overlapping_frames(second_storage)
    second_result = process_visual_assets(list(reversed(second_frames)), ROOM_ID, second_storage)
    assert second_result.available is True
    assert len(second_result.panoramas) == 1
    assert second_result.panoramas[0].source_frame_ids == panorama.source_frame_ids
    assert second_result.panoramas[0].width == panorama.width
    assert second_result.panoramas[0].height == panorama.height
    for left, right in zip(result.wall_candidates, second_result.wall_candidates):
        assert left.frame_id == right.frame_id
        assert left.candidate_id == right.candidate_id
        assert left.image.relative_path == right.image.relative_path
        assert np.array_equal(
            cv2.imread(str(storage / left.image.relative_path)),
            cv2.imread(str(second_storage / right.image.relative_path)),
        )
    assert np.array_equal(
        cv2.imread(str(storage / panorama.image.relative_path)),
        cv2.imread(str(second_storage / second_result.panoramas[0].image.relative_path)),
    )


def test_accepts_video_processing_result_using_selected_frames(tmp_path: Path) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    selected = overlapping_frames(storage)
    unreadable_extracted = extracted_frame("ignored", 99.0, "frames/does_not_exist.jpg")
    video_result = make_video_result(
        selected_frames=selected,
        extracted_frames=[unreadable_extracted, *selected],
    )

    result = process_visual_assets(video_result, ROOM_ID, storage)

    assert result.available is True
    assert result.error is None
    assert len(result.panoramas) == 1
    assert result.panoramas[0].source_frame_ids == [
        "frame_0001",
        "frame_0002",
        "frame_0003",
    ]
    assert "FRAME_IMAGE_UNREADABLE" not in warning_codes(result)
    assert [c.frame_id for c in result.wall_candidates] == [
        "frame_0001",
        "frame_0002",
        "frame_0003",
    ]
    assert all(c.wall is None for c in result.wall_candidates)


def test_video_result_without_selected_frames_is_unavailable(tmp_path: Path) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    frames = overlapping_frames(storage)
    video_result = make_video_result(selected_frames=[], extracted_frames=frames)

    result = process_visual_assets(video_result, ROOM_ID, storage)

    assert result.available is False
    assert result.panoramas == []
    assert result.wall_candidates == []
    assert "VISUAL_ASSETS_UNAVAILABLE" in warning_codes(result)
    assert result.error
    assert not (storage / "vision").exists()


# ---------------------------------------------------------------------------
# Edge cases: single frame, low texture, insufficient overlap
# ---------------------------------------------------------------------------
def test_single_textured_frame_generates_candidate_without_panorama(tmp_path: Path) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    frame = save_frame(storage, "frame_0001", textured_scene(FRAME_WIDTH, FRAME_HEIGHT, seed=3))

    result = process_visual_assets([frame], ROOM_ID, storage)

    assert_valid_schema(result)
    assert result.available is True
    assert result.error is None
    assert result.panoramas == []
    assert len(result.wall_candidates) == 1
    candidate = result.wall_candidates[0]
    assert candidate.frame_id == "frame_0001"
    assert candidate.wall is None
    assert_valid_asset_ref(storage, candidate.image)
    assert "INSUFFICIENT_FRAME_OVERLAP" in warning_codes(result)
    assert_warnings_are_vision_scoped(result)


def test_low_texture_scene_is_unavailable_non_fatal(tmp_path: Path) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    near_blank = blank_frame(128)
    slight_gradient = np.tile(
        np.linspace(120, 130, FRAME_WIDTH, dtype=np.uint8),
        (FRAME_HEIGHT, 1),
    )
    slight_gradient = cv2.cvtColor(slight_gradient, cv2.COLOR_GRAY2BGR)
    frames = [
        save_frame(storage, "blank_1", near_blank, 0.0),
        save_frame(storage, "blank_2", slight_gradient, 1.0),
    ]

    result = process_visual_assets(frames, ROOM_ID, storage)

    assert_valid_schema(result)
    assert result.available is False
    assert result.panoramas == []
    assert result.wall_candidates == []
    assert result.error
    codes = warning_codes(result)
    assert "LOW_TEXTURE_SCENE" in codes
    assert "VISUAL_ASSETS_UNAVAILABLE" in codes
    assert_warnings_are_vision_scoped(result)
    assert not (storage / "vision").exists()


def test_non_overlapping_frames_warn_but_produce_wall_candidates(tmp_path: Path) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    frames = [
        save_frame(storage, "scene_a", textured_scene(FRAME_WIDTH, FRAME_HEIGHT, seed=1), 0.0),
        save_frame(storage, "scene_b", textured_scene(FRAME_WIDTH, FRAME_HEIGHT, seed=2), 1.0),
    ]

    result = process_visual_assets(frames, ROOM_ID, storage)

    assert_valid_schema(result)
    assert result.available is True
    assert result.error is None
    assert result.panoramas == []
    assert len(result.wall_candidates) == 2
    assert [c.frame_id for c in result.wall_candidates] == ["scene_a", "scene_b"]
    assert all(c.wall is None for c in result.wall_candidates)
    for candidate in result.wall_candidates:
        assert_valid_asset_ref(storage, candidate.image)
    assert "INSUFFICIENT_FRAME_OVERLAP" in warning_codes(result)
    assert_warnings_are_vision_scoped(result)


def test_missing_corrupt_and_unsafe_frame_paths_are_skipped(tmp_path: Path) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    valid = save_frame(storage, "valid", textured_scene(FRAME_WIDTH, FRAME_HEIGHT, seed=5), 0.0)

    missing = extracted_frame("missing", 1.0, "frames/missing.jpg")
    corrupt_path = storage / "frames" / "corrupt.jpg"
    corrupt_path.write_bytes(b"this is not a jpeg")
    corrupt = extracted_frame("corrupt", 2.0, "frames/corrupt.jpg")

    outside_path = storage.parent / "outside.jpg"
    outside_path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(outside_path), textured_scene(FRAME_WIDTH, FRAME_HEIGHT, seed=9))
    traversal = extracted_frame("traversal", 3.0, "../outside.jpg")
    absolute = extracted_frame("absolute", 4.0, str(outside_path))

    result = process_visual_assets(
        [valid, missing, corrupt, traversal, absolute],
        ROOM_ID,
        storage,
    )

    assert_valid_schema(result)
    assert result.available is True
    assert result.error is None
    assert result.panoramas == []
    assert [c.frame_id for c in result.wall_candidates] == ["valid"]
    assert result.wall_candidates[0].wall is None
    assert_valid_asset_ref(storage, result.wall_candidates[0].image)
    codes = warning_codes(result)
    assert "FRAME_IMAGE_UNREADABLE" in codes
    assert "INSUFFICIENT_FRAME_OVERLAP" in codes
    assert_warnings_are_vision_scoped(result)
    # The file outside the room storage was never copied into vision assets.
    for candidate in result.wall_candidates:
        assert "outside" not in candidate.image.relative_path
        assert "outside" not in candidate.image.url


def test_all_unreadable_frames_are_unavailable_non_fatal(tmp_path: Path) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    (storage / "frames").mkdir(parents=True)
    (storage / "frames" / "corrupt.jpg").write_bytes(b"corrupt")
    frames = [
        extracted_frame("missing", 0.0, "frames/missing.jpg"),
        extracted_frame("corrupt", 1.0, "frames/corrupt.jpg"),
        extracted_frame("escaping", 2.0, "../secret.jpg"),
    ]

    result = process_visual_assets(frames, ROOM_ID, storage)

    assert_valid_schema(result)
    assert result.available is False
    assert result.panoramas == []
    assert result.wall_candidates == []
    assert result.error
    codes = warning_codes(result)
    assert "FRAME_IMAGE_UNREADABLE" in codes
    assert "VISUAL_ASSETS_UNAVAILABLE" in codes
    assert_warnings_are_vision_scoped(result)
    assert not (storage / "vision").exists()


def test_empty_frames_are_unavailable_non_fatal(tmp_path: Path) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID

    for empty_input in ([], ()):
        result = process_visual_assets(empty_input, ROOM_ID, storage)
        assert_valid_schema(result)
        assert result.available is False
        assert result.panoramas == []
        assert result.wall_candidates == []
        assert result.error
        assert "VISUAL_ASSETS_UNAVAILABLE" in warning_codes(result)
        assert_warnings_are_vision_scoped(result)
        assert not storage.exists()


def test_frame_limit_and_input_ordering_are_deterministic(tmp_path: Path) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    frames = overlapping_frames(storage, offsets=(0, 80, 160))
    # Pass in reverse order; timestamps still define the deterministic order.
    result = process_visual_assets(
        list(reversed(frames)),
        ROOM_ID,
        storage,
        max_frames=2,
    )

    assert_valid_schema(result)
    assert result.available is True
    assert "FRAMES_LIMITED" in warning_codes(result)
    assert [c.frame_id for c in result.wall_candidates] == [
        "frame_0001",
        "frame_0003",
    ]
    assert result.panoramas
    assert result.panoramas[0].source_frame_ids == ["frame_0001", "frame_0003"]
    assert all(c.wall is None for c in result.wall_candidates)


# ---------------------------------------------------------------------------
# Invalid programmer/input arguments
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "room_id",
    ["", "   ", "../evil", "a/b", "a\\b", "room..id", ".", "..", "bad\x00id"],
)
def test_invalid_room_id_raises_before_touching_storage(tmp_path: Path, room_id: str) -> None:
    storage = tmp_path / "rooms" / "untouched"
    with pytest.raises(ValueError):
        process_visual_assets([], room_id, storage)
    assert not storage.exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_frames": 0},
        {"max_frames": True},
        {"max_working_dimension": 16},
        {"min_texture_score": -1.0},
        {"min_texture_score": math.nan},
        {"min_features": 2},
        {"match_ratio": 0.0},
        {"match_ratio": 1.0},
        {"min_good_matches": 3},
        {"min_inliers": 3},
        {"min_inlier_ratio": 0.0},
        {"min_inlier_ratio": 1.5},
        {"min_panorama_side": 0},
        {"max_panorama_dimension": 10},
        {"max_panorama_pixels": 100},
        {"jpeg_quality": 0},
        {"jpeg_quality": 101},
    ],
)
def test_invalid_parameters_raise_before_touching_storage(
    tmp_path: Path, kwargs: dict[str, object]
) -> None:
    storage = tmp_path / "untouched"
    with pytest.raises(ValueError):
        process_visual_assets([], ROOM_ID, storage, **kwargs)  # type: ignore[arg-type]
    assert not storage.exists()


@pytest.mark.parametrize("bad_frames", [None, "not frames", [object()], 123])
def test_invalid_frames_argument_raises_type_error(tmp_path: Path, bad_frames: object) -> None:
    storage = tmp_path / "untouched"
    with pytest.raises(TypeError):
        process_visual_assets(bad_frames, ROOM_ID, storage)  # type: ignore[arg-type]
    assert not storage.exists()


# ---------------------------------------------------------------------------
# Homography/stitching/storage failures are reported, never raised
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["none", "degenerate"])
def test_homography_failure_warns_without_panorama(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    frames = overlapping_frames(storage)

    def fake_find_homography(src, dst, *args, **kwargs):
        if mode == "none":
            return None, None
        bad_matrix = np.array(
            [[1e9, 0.0, 0.0], [0.0, 1e9, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return bad_matrix, np.ones((src.shape[0], 1), dtype=np.uint8)

    monkeypatch.setattr(
        visual_reconstruction.cv2,
        "findHomography",
        fake_find_homography,
    )

    result = process_visual_assets(frames, ROOM_ID, storage)

    assert_valid_schema(result)
    assert result.available is True
    assert result.error is None
    assert result.panoramas == []
    assert len(result.wall_candidates) == 3
    assert all(c.wall is None for c in result.wall_candidates)
    for candidate in result.wall_candidates:
        assert_valid_asset_ref(storage, candidate.image)
    assert "PANORAMA_STITCHING_FAILED" in warning_codes(result)
    assert_warnings_are_vision_scoped(result)


def test_stitch_exception_warns_and_keeps_wall_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    frames = overlapping_frames(storage)

    def failing_warp(*args, **kwargs):
        raise cv2.error("synthetic warp failure")

    monkeypatch.setattr(visual_reconstruction.cv2, "warpPerspective", failing_warp)

    result = process_visual_assets(frames, ROOM_ID, storage)

    assert_valid_schema(result)
    assert result.available is True
    assert result.error is None
    assert result.panoramas == []
    assert len(result.wall_candidates) == 3
    assert "PANORAMA_STITCHING_FAILED" in warning_codes(result)
    assert_warnings_are_vision_scoped(result)


def test_output_write_failure_is_non_fatal_and_cleans_staging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    storage = tmp_path / "storage" / "rooms" / ROOM_ID
    frames = overlapping_frames(storage)

    monkeypatch.setattr(
        visual_reconstruction.cv2,
        "imwrite",
        lambda *args, **kwargs: False,
    )

    result = process_visual_assets(frames, ROOM_ID, storage)

    assert_valid_schema(result)
    assert result.available is False
    assert result.panoramas == []
    assert result.wall_candidates == []
    assert result.error
    codes = warning_codes(result)
    assert "VISUAL_ASSET_WRITE_FAILED" in codes
    assert "VISUAL_ASSETS_UNAVAILABLE" in codes
    assert_warnings_are_vision_scoped(result)
    assert not (storage / "vision").exists()
    assert list(storage.glob(".vision-staging-*")) == []
