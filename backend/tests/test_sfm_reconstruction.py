"""Tests for CPU-only sparse Structure-from-Motion (synthetic data only).

The full multi-view fixture is generated programmatically by rendering
textured 3D planes at different depths/orientations through known pinhole
cameras.  This is a genuine non-coplanar synthetic scene for exercising SIFT
matching, essential-matrix pose recovery, triangulation, PnP registration and
incremental point creation.  No network, video file or real calibration data is
required.
"""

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
    SparseReconstructionMetrics,
    SparseReconstructionResult,
    VideoMetadata,
    VideoProcessingResult,
)
from app.services import sfm_reconstruction  # noqa: E402
from app.services.sfm_reconstruction import (  # noqa: E402
    build_camera_intrinsics,
    compose_pose,
    reconstruct_sparse_scene,
)

ROOM_ID = "room-sfm-test"
FRAME_WIDTH = 640
FRAME_HEIGHT = 480


# ---------------------------------------------------------------------------
# Synthetic scene helpers
# ---------------------------------------------------------------------------
def synthetic_texture(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 1.0)
    for index in range(60):
        x = int(rng.integers(0, size))
        y = int(rng.integers(0, size))
        color = tuple(int(channel) for channel in rng.integers(0, 256, 3))
        if index % 2 == 0:
            x2 = min(size - 1, x + int(rng.integers(8, 45)))
            y2 = min(size - 1, y + int(rng.integers(8, 45)))
            cv2.rectangle(base, (x, y), (x2, y2), color, -1)
        else:
            cv2.circle(base, (x, y), int(rng.integers(4, 18)), color, -1)
    return base


def _rot_x(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(angle), -math.sin(angle)],
            [0.0, math.sin(angle), math.cos(angle)],
        ],
        dtype=np.float64,
    )


def _rot_y(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    return np.array(
        [
            [math.cos(angle), 0.0, math.sin(angle)],
            [0.0, 1.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle)],
        ],
        dtype=np.float64,
    )


def _project_3d(point: np.ndarray, rotation: np.ndarray, translation: np.ndarray, K: np.ndarray) -> np.ndarray:
    cam = rotation @ np.asarray(point, dtype=np.float64) + translation
    pixel = K @ cam
    return pixel[:2] / pixel[2]


def _render_plane(
    canvas: np.ndarray,
    texture: np.ndarray,
    corners_3d: list[tuple[float, float, float]],
    rotation: np.ndarray,
    translation: np.ndarray,
    K: np.ndarray,
) -> None:
    height, width = canvas.shape[:2]
    texture_height, texture_width = texture.shape[:2]
    projected: list[list[float]] = []
    for corner in corners_3d:
        cam = rotation @ np.asarray(corner, dtype=np.float64) + translation
        if cam[2] <= 0.1:
            return
        pixel = K @ cam
        projected.append([pixel[0] / pixel[2], pixel[1] / pixel[2]])
    src = np.float32(
        [
            [0, 0],
            [texture_width - 1, 0],
            [texture_width - 1, texture_height - 1],
            [0, texture_height - 1],
        ]
    )
    dst = np.float32(projected)
    try:
        homography = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(
            texture,
            homography,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        mask = cv2.warpPerspective(
            np.full((texture_height, texture_width), 255, dtype=np.uint8),
            homography,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    except cv2.error:
        return
    canvas[mask > 0] = warped[mask > 0]


def make_synthetic_room_scene(storage_dir: Path, frame_count: int = 4) -> list[ExtractedFrame]:
    """Render a deterministic non-coplanar textured scene from several views."""

    intrinsics = build_camera_intrinsics(FRAME_WIDTH, FRAME_HEIGHT, 65.0)
    K = np.array(
        [
            [intrinsics.fx_px, 0.0, intrinsics.cx_px],
            [0.0, intrinsics.fy_px, intrinsics.cy_px],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    planes = [
        (
            [(-4, -3, 6), (4, -3, 6), (4, 3, 6), (-4, 3, 6)],
            synthetic_texture(400, 1),
        ),
        (
            [(-3, -3, 0), (-3, -3, 7), (-3, 3, 7), (-3, 3, 0)],
            synthetic_texture(400, 2),
        ),
        (
            [(-3, 2.5, 0), (4, 2.5, 0), (4, 2.5, 8), (-3, 2.5, 8)],
            synthetic_texture(400, 3),
        ),
        (
            [(3, -3, 0), (3, -3, 7), (3, 3, 7), (3, 3, 0)],
            synthetic_texture(400, 4),
        ),
    ]
    centers = [
        (0.0, 0.0, 0.0),
        (0.7, 0.05, 0.25),
        (-0.45, 0.15, 0.55),
        (0.3, -0.15, 0.95),
    ]
    frames: list[ExtractedFrame] = []
    frames_dir = storage_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for index in range(frame_count):
        rotation = _rot_x(-3.0 + index * 2.0) @ _rot_y(-8.0 + index * 5.0)
        center = np.asarray(centers[index], dtype=np.float64)
        translation = -(rotation @ center)
        canvas = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        for corners, texture in [planes[0], planes[3], planes[1], planes[2]]:
            _render_plane(canvas, texture, corners, rotation, translation, K)
        relative_path = f"frames/frame_{index:04d}.jpg"
        destination = storage_dir / relative_path
        assert cv2.imwrite(str(destination), canvas)
        frames.append(
            ExtractedFrame(
                frame_id=f"frame_{index:04d}",
                timestamp_s=float(index) * 0.5,
                image=AssetRef(
                    relative_path=relative_path,
                    url=f"/api/rooms/{ROOM_ID}/assets/{relative_path}",
                ),
                width=FRAME_WIDTH,
                height=FRAME_HEIGHT,
                blur_score=100.0,
            )
        )
    return frames


def extracted_frame(
    frame_id: str,
    timestamp_s: float,
    relative_path: str,
    *,
    width: int = 320,
    height: int = 240,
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


def save_textured_frame(
    storage_dir: Path,
    frame_id: str,
    image: np.ndarray,
    timestamp_s: float,
) -> ExtractedFrame:
    frames_dir = storage_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    relative_path = f"frames/{frame_id}.jpg"
    assert cv2.imwrite(str(storage_dir / relative_path), image)
    return extracted_frame(
        frame_id,
        timestamp_s,
        relative_path,
        width=int(image.shape[1]),
        height=int(image.shape[0]),
    )


def make_video_result(selected_frames: list[ExtractedFrame]) -> VideoProcessingResult:
    metadata = VideoMetadata(
        filename="room.mp4",
        content_type="video/mp4",
        size_bytes=2048,
        duration_s=4.0,
        width=FRAME_WIDTH,
        height=FRAME_HEIGHT,
        fps=10.0,
        codec="mp4v",
    )
    return VideoProcessingResult(
        room_id=ROOM_ID,
        video=metadata,
        extracted_frames=[],
        selected_frames=selected_frames,
    )


def warning_codes(result: SparseReconstructionResult) -> list[str]:
    return [warning.code for warning in result.warnings]


def assert_valid_schema_and_invariants(result: SparseReconstructionResult) -> None:
    assert isinstance(result, SparseReconstructionResult)
    validated = SparseReconstructionResult.model_validate(result.model_dump())
    assert validated == result
    roundtrip = SparseReconstructionResult.model_validate_json(result.model_dump_json())
    assert roundtrip == result
    assert isinstance(result.model_dump(mode="json"), dict)
    assert result.room_id == ROOM_ID
    assert result.scale_calibrated is False
    for warning in result.warnings:
        assert warning.code
        assert warning.message
        assert warning.stage == "vision"

    assert result.metrics.registered_frames == len(result.cameras)
    assert result.metrics.registered_frames == len(result.registered_frame_ids)
    assert result.metrics.point_count == len(result.points)
    assert result.metrics.observation_count == len(result.observations)
    assert [camera.frame_id for camera in result.cameras] == result.registered_frame_ids
    assert len(set(result.registered_frame_ids)) == len(result.registered_frame_ids)

    point_ids = {point.point_id for point in result.points}
    assert len(point_ids) == len(result.points)
    frame_ids = set(result.registered_frame_ids)
    errors: list[float] = []
    for point in result.points:
        assert len(point.xyz) == 3
        assert all(math.isfinite(value) for value in point.xyz)
    for camera in result.cameras:
        assert len(camera.rotation) == 3
        assert all(len(row) == 3 for row in camera.rotation)
        assert all(math.isfinite(value) for row in camera.rotation for value in row)
        assert len(camera.translation) == 3
        assert all(math.isfinite(value) for value in camera.translation)
        rotation = np.asarray(camera.rotation, dtype=np.float64)
        assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
        assert float(np.linalg.det(rotation)) == pytest.approx(1.0, abs=1e-6)
    for observation in result.observations:
        assert observation.frame_id in frame_ids
        assert observation.point_id in point_ids
        assert math.isfinite(observation.x_px) and observation.x_px >= 0.0
        assert math.isfinite(observation.y_px) and observation.y_px >= 0.0
        assert observation.reprojection_error_px is not None
        assert math.isfinite(observation.reprojection_error_px)
        assert observation.reprojection_error_px >= 0.0
        errors.append(observation.reprojection_error_px)
    if errors:
        assert result.metrics.mean_reprojection_error_px == pytest.approx(
            float(np.mean(errors)), rel=1e-9, abs=1e-9
        )
        assert result.metrics.median_reprojection_error_px == pytest.approx(
            float(np.median(errors)), rel=1e-9, abs=1e-9
        )
    else:
        assert result.metrics.mean_reprojection_error_px is None
        assert result.metrics.median_reprojection_error_px is None
    if result.available:
        assert result.error is None
    else:
        assert result.error


@pytest.fixture(scope="module")
def synthetic_scene(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[ExtractedFrame]]:
    storage = tmp_path_factory.mktemp("sfm_scene") / "rooms" / ROOM_ID
    frames = make_synthetic_room_scene(storage)
    return storage, frames


# ---------------------------------------------------------------------------
# Intrinsics and geometry math
# ---------------------------------------------------------------------------
def test_build_camera_intrinsics_formula_and_assumptions() -> None:
    for width, height, fov in [(640, 480, 60.0), (320, 240, 65.0), (1080, 1920, 90.0)]:
        intrinsics = build_camera_intrinsics(width, height, fov)
        expected_focal = (width / 2.0) / math.tan(math.radians(fov) / 2.0)
        assert intrinsics.width_px == width
        assert intrinsics.height_px == height
        assert intrinsics.fx_px == pytest.approx(expected_focal)
        assert intrinsics.fy_px == pytest.approx(expected_focal)
        assert intrinsics.cx_px == pytest.approx(width / 2.0)
        assert intrinsics.cy_px == pytest.approx(height / 2.0)
        assert intrinsics.assumed_horizontal_fov_deg == pytest.approx(fov)
        assert intrinsics.note
        assert "not camera-calibrated" in intrinsics.note.lower()

    for bad_width, bad_height, bad_fov in [
        (0, 240, 65.0),
        (320, -1, 65.0),
        (True, 240, 65.0),
        (320, 240, 0.0),
        (320, 240, 180.0),
        (320, 240, float("nan")),
    ]:
        with pytest.raises(ValueError):
            build_camera_intrinsics(bad_width, bad_height, bad_fov)  # type: ignore[arg-type]


def test_projection_and_pose_composition_math() -> None:
    intrinsics = build_camera_intrinsics(640, 480, 60.0)
    K = np.array(
        [
            [intrinsics.fx_px, 0.0, intrinsics.cx_px],
            [0.0, intrinsics.fy_px, intrinsics.cy_px],
            [0.0, 0.0, 1.0],
        ]
    )
    rotation_old = _rot_y(12.0) @ _rot_x(-7.0)
    translation_old = np.array([0.3, -0.2, 0.5])
    rotation_rel = _rot_y(-4.0) @ _rot_x(3.0)
    translation_rel = np.array([1.0, 0.1, -0.25])
    point = np.array([-0.5, 0.4, 5.0])

    rotation_composed, translation_composed = compose_pose(
        rotation_old, translation_old, rotation_rel, translation_rel
    )
    assert np.allclose(rotation_composed, rotation_rel @ rotation_old)
    assert np.allclose(
        translation_composed,
        rotation_rel @ translation_old + translation_rel,
    )
    cam_old = rotation_old @ point + translation_old
    cam_direct = rotation_rel @ cam_old + translation_rel
    cam_composed = rotation_composed @ point + translation_composed
    assert np.allclose(cam_direct, cam_composed)

    projected = _project_3d(point, rotation_old, translation_old, K)
    single = sfm_reconstruction._project_single(
        point, rotation_old, translation_old, K
    )
    assert single is not None
    assert single[0] == pytest.approx(projected[0])
    assert single[1] == pytest.approx(projected[1])
    assert single[2] == pytest.approx(cam_old[2])
    array_pixels, depths = sfm_reconstruction._project_array(
        np.vstack([point, point + np.array([0.1, 0.0, 0.0])]),
        rotation_old,
        translation_old,
        K,
    )
    assert np.allclose(array_pixels[0], projected)
    assert depths[0] == pytest.approx(cam_old[2])

    with pytest.raises(ValueError):
        compose_pose(np.eye(2), np.zeros(3), np.eye(3), np.zeros(3))
    with pytest.raises(ValueError):
        compose_pose(np.eye(3), np.zeros(3), np.eye(3), np.array([0.0, math.nan, 0.0]))


def test_triangulation_recovers_points_up_to_arbitrary_scale() -> None:
    intrinsics = build_camera_intrinsics(640, 480, 65.0)
    K = np.array(
        [
            [intrinsics.fx_px, 0.0, intrinsics.cx_px],
            [0.0, intrinsics.fy_px, intrinsics.cy_px],
            [0.0, 0.0, 1.0],
        ]
    )
    rotation_a = np.eye(3)
    translation_a = np.zeros(3)
    rotation_b = _rot_y(6.0) @ _rot_x(-2.0)
    camera_b_center = np.array([0.6, 0.1, 0.0])
    translation_b = -(rotation_b @ camera_b_center)

    true_points = np.array(
        [
            [-1.0, -0.5, 5.0],
            [0.5, 0.2, 5.6],
            [1.1, -0.8, 4.5],
            [0.0, 0.6, 6.2],
            [-0.6, 0.9, 4.2],
        ],
        dtype=np.float64,
    )

    def project_all(translation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pixels_a = []
        pixels_b = []
        for point in true_points:
            pixels_a.append(_project_3d(point, rotation_a, translation_a, K))
            pixels_b.append(_project_3d(point, rotation_b, translation, K))
        return np.asarray(pixels_a), np.asarray(pixels_b)

    pixels_a, pixels_b = project_all(translation_b)
    xyz, valid, error_a, error_b = sfm_reconstruction._triangulate_points(
        pixels_a,
        pixels_b,
        rotation_a,
        translation_a,
        rotation_b,
        translation_b,
        K,
        min_triangulation_angle_deg=1.0,
        max_reprojection_error_px=1e-3,
    )
    assert np.all(valid)
    assert np.all(error_a < 1e-6)
    assert np.all(error_b < 1e-6)

    # Geometry is recovered up to one arbitrary global scale.  Scaling the
    # baseline and pixel-consistent world points by lambda recovers lambda * X.
    scale = 2.5
    scaled_xyz, scaled_valid, _, _ = sfm_reconstruction._triangulate_points(
        pixels_a,
        pixels_b,
        rotation_a,
        translation_a,
        rotation_b,
        translation_b * scale,
        K,
        min_triangulation_angle_deg=1.0,
        max_reprojection_error_px=1e-3,
    )
    assert np.all(scaled_valid)
    assert np.allclose(scaled_xyz, scale * xyz, atol=1e-6)
    for first in range(len(true_points)):
        for second in range(first + 1, len(true_points)):
            base_distance = float(np.linalg.norm(xyz[first] - xyz[second]))
            scaled_distance = float(
                np.linalg.norm(scaled_xyz[first] - scaled_xyz[second])
            )
            assert scaled_distance == pytest.approx(scale * base_distance, rel=1e-6)

    # Identical camera poses are degenerate (zero parallax) and must be rejected.
    degenerate_xyz, degenerate_valid, _, _ = (
        sfm_reconstruction._triangulate_points(
            pixels_a,
            pixels_b,
            rotation_a,
            translation_a,
            rotation_a,
            translation_a,
            K,
            min_triangulation_angle_deg=1.0,
            max_reprojection_error_px=1e-3,
        )
    )
    assert not np.any(degenerate_valid)
    assert np.allclose(degenerate_xyz, 0.0)


# ---------------------------------------------------------------------------
# Full synthetic reconstruction and determinism
# ---------------------------------------------------------------------------
def test_full_synthetic_multiview_reconstruction_is_valid_and_deterministic(
    synthetic_scene: tuple[Path, list[ExtractedFrame]],
) -> None:
    storage, frames = synthetic_scene
    video_result = make_video_result(frames)

    result = reconstruct_sparse_scene(
        video_result,
        ROOM_ID,
        storage,
        max_features=1000,
    )

    assert_valid_schema_and_invariants(result)
    assert result.available is True
    assert result.error is None
    assert result.scale_calibrated is False
    assert result.intrinsics is not None
    assert result.intrinsics.width_px == FRAME_WIDTH
    assert result.intrinsics.height_px == FRAME_HEIGHT
    expected_focal = (FRAME_WIDTH / 2.0) / math.tan(math.radians(65.0) / 2.0)
    assert result.intrinsics.fx_px == pytest.approx(expected_focal)
    assert result.intrinsics.fy_px == pytest.approx(expected_focal)
    assert result.intrinsics.cx_px == pytest.approx(FRAME_WIDTH / 2.0)
    assert result.intrinsics.cy_px == pytest.approx(FRAME_HEIGHT / 2.0)
    assert result.intrinsics.assumed_horizontal_fov_deg == pytest.approx(65.0)

    assert len(result.cameras) == len(frames)
    assert set(result.registered_frame_ids) == {frame.frame_id for frame in frames}
    first_camera = result.cameras[0]
    assert np.allclose(first_camera.rotation, np.eye(3))
    assert first_camera.translation == pytest.approx((0.0, 0.0, 0.0))
    assert result.metrics.registered_frames >= 3
    assert result.metrics.point_count >= 30
    assert result.metrics.observation_count > result.metrics.point_count
    assert result.metrics.mean_reprojection_error_px is not None
    assert 0.0 <= result.metrics.mean_reprojection_error_px <= 4.0
    assert result.metrics.median_reprojection_error_px is not None
    assert 0.0 <= result.metrics.median_reprojection_error_px <= 4.0
    assert all(
        observation.reprojection_error_px is not None
        and observation.reprojection_error_px <= 4.0
        for observation in result.observations
    )

    # Deterministic rerun, including reversed input order (ordering uses
    # timestamp/frame_id).
    second = reconstruct_sparse_scene(
        list(reversed(frames)),
        ROOM_ID,
        storage,
        max_features=1000,
    )
    assert second == result


def test_decoded_size_and_working_dimension_drive_intrinsics(
    synthetic_scene: tuple[Path, list[ExtractedFrame]],
) -> None:
    storage, frames = synthetic_scene
    metadata_mismatched = [
        frame.model_copy(update={"width": 999, "height": 777}) for frame in frames
    ]
    result = reconstruct_sparse_scene(
        metadata_mismatched,
        ROOM_ID,
        storage,
        max_features=1000,
        max_working_dimension=320,
    )
    assert_valid_schema_and_invariants(result)
    assert result.available is True
    assert result.intrinsics is not None
    assert result.intrinsics.width_px == 320
    assert result.intrinsics.height_px == 240
    expected_focal = (320 / 2.0) / math.tan(math.radians(65.0) / 2.0)
    assert result.intrinsics.fx_px == pytest.approx(expected_focal)
    assert result.intrinsics.assumed_horizontal_fov_deg == pytest.approx(65.0)


def test_frame_limit_warns_and_limits_processed_frames(
    synthetic_scene: tuple[Path, list[ExtractedFrame]],
) -> None:
    storage, frames = synthetic_scene
    result = reconstruct_sparse_scene(
        frames,
        ROOM_ID,
        storage,
        max_features=1000,
        max_frames=2,
    )
    assert_valid_schema_and_invariants(result)
    assert "FRAMES_LIMITED" in warning_codes(result)
    assert result.available is False
    assert result.error
    assert result.metrics.registered_frames <= 2
    assert any(
        warning.code == "FRAMES_LIMITED" and "2 frame(s)" in warning.message
        for warning in result.warnings
    )


# ---------------------------------------------------------------------------
# Failure cases
# ---------------------------------------------------------------------------
def test_empty_frames_are_unavailable(tmp_path: Path) -> None:
    storage = tmp_path / "untouched-storage"
    empty_video = make_video_result([])
    for frames in ([], (), empty_video):
        result = reconstruct_sparse_scene(frames, ROOM_ID, storage)
        assert_valid_schema_and_invariants(result)
        assert result.available is False
        assert result.error
        assert result.intrinsics is None
        assert result.cameras == []
        assert result.points == []
        assert result.observations == []
        assert result.metrics == SparseReconstructionMetrics(
            registered_frames=0,
            point_count=0,
            observation_count=0,
            mean_reprojection_error_px=None,
            median_reprojection_error_px=None,
        )
        assert "SFM_INSUFFICIENT_FRAMES" in warning_codes(result)
        assert "SFM_RECONSTRUCTION_UNAVAILABLE" in warning_codes(result)
    assert not storage.exists()


def test_single_frame_is_unavailable(tmp_path: Path) -> None:
    storage = tmp_path / "rooms" / ROOM_ID
    frame = save_textured_frame(
        storage,
        "only",
        synthetic_texture(320, 4)[:240, :320],
        0.0,
    )
    result = reconstruct_sparse_scene([frame], ROOM_ID, storage)
    assert_valid_schema_and_invariants(result)
    assert result.available is False
    assert result.error
    assert result.intrinsics is None
    assert result.metrics.registered_frames == 0
    assert result.metrics.point_count == 0
    assert "SFM_INSUFFICIENT_FRAMES" in warning_codes(result)


def test_missing_corrupt_and_unsafe_frame_paths_are_skipped(tmp_path: Path) -> None:
    storage = tmp_path / "rooms" / ROOM_ID
    corrupt_path = storage / "frames" / "corrupt.jpg"
    corrupt_path.parent.mkdir(parents=True)
    corrupt_path.write_bytes(b"not-a-jpeg")
    outside = tmp_path / "outside.jpg"
    assert cv2.imwrite(str(outside), synthetic_texture(320, 5)[:240, :320])

    bad_frames = [
        extracted_frame("missing", 0.0, "frames/missing.jpg"),
        extracted_frame("corrupt", 1.0, "frames/corrupt.jpg"),
        extracted_frame("traversal", 2.0, "../outside.jpg"),
        extracted_frame("absolute", 3.0, str(outside)),
    ]
    result = reconstruct_sparse_scene(bad_frames, ROOM_ID, storage)
    assert_valid_schema_and_invariants(result)
    assert result.available is False
    assert result.error
    assert result.intrinsics is None
    assert result.metrics.registered_frames == 0
    assert "FRAME_IMAGE_UNREADABLE" in warning_codes(result)
    assert "SFM_RECONSTRUCTION_UNAVAILABLE" in warning_codes(result)


def test_unreadable_frames_are_skipped_with_valid_synthetic_frames(
    synthetic_scene: tuple[Path, list[ExtractedFrame]],
) -> None:
    storage, frames = synthetic_scene
    corrupt_path = storage / "frames" / "corrupt_sfm_test.jpg"
    corrupt_path.write_bytes(b"corrupt")
    extra_frames = [
        extracted_frame("missing_frame", 99.0, "frames/missing_sfm_test.jpg"),
        extracted_frame("corrupt_frame", 100.0, "frames/corrupt_sfm_test.jpg"),
    ]
    result = reconstruct_sparse_scene(
        [*frames, *extra_frames],
        ROOM_ID,
        storage,
        max_features=1000,
    )
    assert_valid_schema_and_invariants(result)
    assert result.available is True
    assert result.error is None
    assert "FRAME_IMAGE_UNREADABLE" in warning_codes(result)
    assert "missing_frame" not in result.registered_frame_ids
    assert "corrupt_frame" not in result.registered_frame_ids


def test_low_texture_frames_are_unavailable(tmp_path: Path) -> None:
    storage = tmp_path / "rooms" / ROOM_ID
    blank = np.full((240, 320, 3), 128, dtype=np.uint8)
    gradient = np.tile(np.linspace(120, 130, 320, dtype=np.uint8), (240, 1))
    gradient = cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)
    frames = [
        save_textured_frame(storage, "blank", blank, 0.0),
        save_textured_frame(storage, "gradient", gradient, 1.0),
    ]
    result = reconstruct_sparse_scene(frames, ROOM_ID, storage)
    assert_valid_schema_and_invariants(result)
    assert result.available is False
    assert result.error
    assert result.intrinsics is None
    assert "LOW_TEXTURE_SCENE" in warning_codes(result)
    assert "SFM_RECONSTRUCTION_UNAVAILABLE" in warning_codes(result)


def test_non_overlapping_textured_frames_are_unavailable(tmp_path: Path) -> None:
    storage = tmp_path / "rooms" / ROOM_ID
    rng_scene = np.random.default_rng(123)
    del rng_scene
    frames: list[ExtractedFrame] = []
    for index, seed in enumerate((11, 29, 47)):
        rng = np.random.default_rng(seed)
        image = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        image = cv2.GaussianBlur(image, (0, 0), 1.0)
        for _ in range(30):
            x = int(rng.integers(0, 320))
            y = int(rng.integers(0, 240))
            color = tuple(int(channel) for channel in rng.integers(0, 256, 3))
            cv2.circle(image, (x, y), int(rng.integers(3, 15)), color, -1)
        frames.append(
            save_textured_frame(storage, f"scene_{index}", image, float(index))
        )
    result = reconstruct_sparse_scene(
        frames, ROOM_ID, storage, max_features=1000
    )
    assert_valid_schema_and_invariants(result)
    assert result.available is False
    assert result.error
    assert result.cameras == []
    assert result.points == []
    assert result.observations == []
    assert result.metrics.registered_frames == 0
    assert "INSUFFICIENT_FRAME_OVERLAP" in warning_codes(result)
    assert "SFM_INITIALIZATION_FAILED" in warning_codes(result)
    assert "SFM_RECONSTRUCTION_UNAVAILABLE" in warning_codes(result)


def test_insufficient_registered_frames_and_points_are_unavailable(
    synthetic_scene: tuple[Path, list[ExtractedFrame]],
) -> None:
    storage, frames = synthetic_scene
    result = reconstruct_sparse_scene(
        frames,
        ROOM_ID,
        storage,
        max_features=1000,
        min_registered_frames=5,
        min_points=100000,
    )
    assert_valid_schema_and_invariants(result)
    assert result.available is False
    assert result.error
    codes = warning_codes(result)
    assert "SFM_INSUFFICIENT_REGISTERED_FRAMES" in codes
    assert "SFM_INSUFFICIENT_POINTS" in codes
    assert "SFM_RECONSTRUCTION_UNAVAILABLE" in codes
    # Partial measured reconstruction is reported honestly with matching metrics.
    assert result.metrics.registered_frames == 4
    assert result.metrics.point_count > 0
    assert result.metrics.point_count < 100000
    assert result.metrics.observation_count > 0


def test_duplicate_frame_ids_are_skipped(
    synthetic_scene: tuple[Path, list[ExtractedFrame]],
) -> None:
    storage, frames = synthetic_scene
    duplicated = [*frames, frames[0]]
    result = reconstruct_sparse_scene(
        duplicated,
        ROOM_ID,
        storage,
        max_features=1000,
    )
    assert_valid_schema_and_invariants(result)
    assert result.available is True
    assert "DUPLICATE_FRAME_ID" in warning_codes(result)
    assert len(result.registered_frame_ids) == len(frames)


# ---------------------------------------------------------------------------
# Invalid programmer/input arguments
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "room_id",
    ["", "   ", "../evil", "a/b", "a\\b", "room..id", ".", "..", "bad\x00id"],
)
def test_invalid_room_id_raises_before_touching_storage(
    tmp_path: Path, room_id: str
) -> None:
    storage = tmp_path / "untouched"
    with pytest.raises(ValueError):
        reconstruct_sparse_scene([], room_id, storage)
    assert not storage.exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"assumed_horizontal_fov_deg": 0.0},
        {"assumed_horizontal_fov_deg": 180.0},
        {"assumed_horizontal_fov_deg": math.nan},
        {"max_frames": 1},
        {"max_frames": True},
        {"max_frames": 2.5},
        {"max_features": 4},
        {"match_ratio": 0.0},
        {"match_ratio": 1.0},
        {"match_ratio": math.nan},
        {"min_good_matches": 4},
        {"min_inliers": 4},
        {"max_reprojection_error_px": 0.0},
        {"max_reprojection_error_px": math.inf},
        {"min_registered_frames": 1},
        {"min_points": 0},
        {"max_points": 0},
        {"max_working_dimension": 16},
        {"min_texture_score": -1.0},
        {"min_frame_features": 2},
        {"match_window": 0},
        {"ransac_threshold_px": 0.0},
        {"min_triangulation_angle_deg": -1.0},
        {"min_triangulation_angle_deg": 90.0},
        {"max_init_candidates": 0},
        {"rng_seed": -1},
    ],
)
def test_invalid_parameters_raise_before_touching_storage(
    tmp_path: Path, kwargs: dict[str, object]
) -> None:
    storage = tmp_path / "untouched"
    with pytest.raises(ValueError):
        reconstruct_sparse_scene([], ROOM_ID, storage, **kwargs)  # type: ignore[arg-type]
    assert not storage.exists()


@pytest.mark.parametrize(
    "bad_frames", [None, "not frames", [object()], 123, b"bytes"]
)
def test_invalid_frames_argument_raises_type_error(
    tmp_path: Path, bad_frames: object
) -> None:
    storage = tmp_path / "untouched"
    with pytest.raises(TypeError):
        reconstruct_sparse_scene(bad_frames, ROOM_ID, storage)  # type: ignore[arg-type]
    assert not storage.exists()


@pytest.mark.parametrize("bad_storage", [None, 123, object()])
def test_invalid_storage_argument_raises_type_error(
    tmp_path: Path, bad_storage: object
) -> None:
    with pytest.raises(TypeError):
        reconstruct_sparse_scene([], ROOM_ID, bad_storage)  # type: ignore[arg-type]


def test_storage_path_accepts_string(tmp_path: Path) -> None:
    storage = tmp_path / "str-storage"
    result = reconstruct_sparse_scene([], ROOM_ID, str(storage))
    assert result.available is False
    assert result.error
    assert not storage.exists()
