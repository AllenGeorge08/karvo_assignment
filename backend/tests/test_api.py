"""HTTP API integration tests for RoomVision (temporary local storage)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


def _moving_frame(index: int, size: tuple[int, int] = (320, 240)) -> np.ndarray:
    width, height = size
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    y, x = np.indices((height, width))
    stripes = np.where(((x // 6 + y // 6 + index) % 2) == 0, 60, 20).astype(np.uint8)
    frame[:, :, 0] = stripes
    frame[:, :, 1] = stripes
    frame[:, :, 2] = stripes
    cx = 30 + (index * 9) % (width - 60)
    cy = 30 + (index * 7) % (height - 60)
    cv2.rectangle(frame, (cx, cy), (cx + 35, cy + 35), (255, 255, 255), -1)
    cv2.circle(frame, (cx + 5, cy + 5), 8, (0, 0, 255), -1)
    return frame


def _make_video_bytes(tmp_path: Path, *, duration_s: float = 2.0) -> bytes:
    video_path = tmp_path / "walkthrough.avi"
    fps = 10.0
    size = (320, 240)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened()
    try:
        for index in range(max(1, int(round(duration_s * fps)))):
            writer.write(_moving_frame(index))
    finally:
        writer.release()
    return video_path.read_bytes()


def _client(tmp_path: Path, **overrides) -> TestClient:
    settings = Settings(storage_dir=tmp_path / "storage", **overrides)
    app = create_app(settings)
    return TestClient(app)


def _wait_for_status(client: TestClient, room_id: str, expected: set[str], timeout_s: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last: dict = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/rooms/{room_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in expected:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Room {room_id} did not reach {expected}; last status={last.get('status')}")


def _calibration_payload() -> dict:
    return {
        "dimensions": {
            "width": {"value_m": 3.0, "source": "user_measured", "note": None},
            "length": {"value_m": 4.0, "source": "user_measured", "note": None},
            "height": {"value_m": 2.5, "source": "user_measured", "note": None},
        },
        "reference_measurement": None,
    }


def _upload_video(client: TestClient, data: bytes, filename: str = "walkthrough.avi", content_type: str = "video/x-msvideo"):
    return client.post(
        "/api/rooms",
        files={"video": (filename, data, content_type)},
    )


def test_health_and_error_envelope(tmp_path: Path) -> None:
    client = _client(tmp_path)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    missing = client.get("/api/rooms/does-not-exist")
    assert missing.status_code == 404
    body = missing.json()
    assert body["error"]["code"] == "ROOM_NOT_FOUND"
    assert body["error"]["message"]


def test_upload_validation_errors(tmp_path: Path) -> None:
    client = _client(tmp_path)

    bad_ext = _upload_video(client, b"hello", filename="video.txt", content_type="text/plain")
    assert bad_ext.status_code == 415
    assert bad_ext.json()["error"]["code"] == "INVALID_VIDEO_FORMAT"

    bad_type = _upload_video(client, b"hello", filename="video.mp4", content_type="text/plain")
    assert bad_type.status_code == 415
    assert bad_type.json()["error"]["code"] == "INVALID_VIDEO_FORMAT"

    empty = _upload_video(client, b"", filename="video.mp4", content_type="video/mp4")
    assert empty.status_code == 422
    assert empty.json()["error"]["code"] == "VIDEO_UNREADABLE"

    # No partial room directories should be left behind by rejected uploads.
    rooms_dir = tmp_path / "storage" / "rooms"
    assert not rooms_dir.exists() or list(rooms_dir.iterdir()) == []


def test_upload_too_large_rejected(tmp_path: Path) -> None:
    client = _client(tmp_path, max_video_size_mb=0.001)
    response = _upload_video(client, b"x" * 4096, filename="big.mp4", content_type="video/mp4")
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "VIDEO_TOO_LARGE"


def test_corrupt_video_marks_room_failed(tmp_path: Path) -> None:
    client = _client(tmp_path)
    response = _upload_video(client, b"not a real video", filename="broken.mp4", content_type="video/mp4")
    assert response.status_code == 201
    room_id = response.json()["room_id"]
    failed = _wait_for_status(client, room_id, {"failed"})
    assert failed["error"]["code"] in {"VIDEO_UNREADABLE", "VIDEO_PROCESSING_FAILED", "NO_USABLE_FRAMES"}
    video_stage = next(stage for stage in failed["stages"] if stage["stage"] == "video")
    assert video_stage["status"] == "failed"
    # Failed rooms reject calibration/scene mutations with INVALID_STATE.
    blocked = client.put(f"/api/rooms/{room_id}/calibration", json=_calibration_payload())
    assert blocked.status_code == 409
    assert blocked.json()["error"]["code"] == "INVALID_STATE"


def test_full_upload_calibration_scene_and_glb_flow(tmp_path: Path) -> None:
    client = _client(tmp_path)
    video_bytes = _make_video_bytes(tmp_path)

    upload = _upload_video(client, video_bytes)
    assert upload.status_code == 201, upload.text
    created = upload.json()
    room_id = created["room_id"]
    assert created["status"] == "processing_video"
    assert created["room_id"]

    ready_for_calibration = _wait_for_status(client, room_id, {"awaiting_calibration", "failed"})
    assert ready_for_calibration["status"] == "awaiting_calibration", ready_for_calibration
    assert ready_for_calibration["video_processing"] is not None
    frames = ready_for_calibration["video_processing"]["extracted_frames"]
    assert len(frames) >= 1

    # Extracted frames and their API URLs are served from local storage.
    frame = frames[0]
    frame_response = client.get(frame["image"]["url"])
    assert frame_response.status_code == 200
    assert frame_response.headers["content-type"].startswith("image/")
    assert len(frame_response.content) > 0

    # Scene generation requires calibration.
    missing_calibration = client.post(f"/api/rooms/{room_id}/scene")
    assert missing_calibration.status_code == 409
    assert missing_calibration.json()["error"]["code"] == "CALIBRATION_REQUIRED"
    assert client.get(f"/api/rooms/{room_id}/scene").status_code == 409
    assert client.get(f"/api/rooms/{room_id}/glb").status_code == 409

    calibration = client.put(f"/api/rooms/{room_id}/calibration", json=_calibration_payload())
    assert calibration.status_code == 200, calibration.text
    calibrated = calibration.json()
    assert calibrated["status"] == "awaiting_calibration"
    assert calibrated["calibration"]["dimensions"]["width"]["value_m"] == 3.0
    assert calibrated["scene"] is None

    scene_response = client.post(f"/api/rooms/{room_id}/scene")
    assert scene_response.status_code == 200, scene_response.text
    ready = scene_response.json()
    assert ready["status"] == "ready"
    assert ready["scene"]["dimensions"]["length"]["value_m"] == 4.0
    assert ready["scene"]["glb"]["relative_path"] == "scene/room.glb"
    assert ready["scene"]["glb"]["url"] == f"/api/rooms/{room_id}/glb"

    fetched_scene = client.get(f"/api/rooms/{room_id}/scene")
    assert fetched_scene.status_code == 200
    assert fetched_scene.json()["room_id"] == room_id

    glb_response = client.get(f"/api/rooms/{room_id}/glb")
    assert glb_response.status_code == 200
    assert glb_response.headers["content-type"].startswith("model/gltf-binary")
    glb_bytes = glb_response.content
    assert glb_bytes[:4] == b"glTF"
    assert len(glb_bytes) == ready["scene"]["glb_size_bytes"]

    glb_path = tmp_path / "downloaded.glb"
    glb_path.write_bytes(glb_bytes)
    loaded = trimesh.load(glb_path, file_type="glb", force="scene")
    assert isinstance(loaded, trimesh.Scene)
    bounds = np.asarray(loaded.bounds)
    assert np.allclose(bounds[0], [0.0, 0.0, 0.0], atol=1e-4)
    assert np.allclose(bounds[1], [3.0, 2.5, 4.0], atol=1e-4)
    assert sorted(loaded.geometry.keys()) == sorted(
        ["floor", "ceiling", "wall_x_max", "wall_x_min", "wall_z_max", "wall_z_min"]
    )

    # Updating calibration invalidates the previous scene.
    updated_payload = _calibration_payload()
    updated_payload["dimensions"]["width"] = {
        "value_m": 3.5,
        "source": "user_corrected",
        "note": "tape measure correction",
    }
    recalibrated = client.put(f"/api/rooms/{room_id}/calibration", json=updated_payload)
    assert recalibrated.status_code == 200
    assert recalibrated.json()["status"] == "awaiting_calibration"
    assert recalibrated.json()["scene"] is None
    assert recalibrated.json()["calibration"]["dimensions"]["width"]["source"] == "user_corrected"
    assert client.get(f"/api/rooms/{room_id}/scene").status_code == 409
    assert client.get(f"/api/rooms/{room_id}/glb").status_code == 409


def test_calibration_validation_and_state_errors(tmp_path: Path) -> None:
    client = _client(tmp_path)
    video_bytes = _make_video_bytes(tmp_path, duration_s=1.2)
    upload = _upload_video(client, video_bytes)
    assert upload.status_code == 201
    room_id = upload.json()["room_id"]

    _wait_for_status(client, room_id, {"awaiting_calibration", "failed"})

    invalid_size = _calibration_payload()
    invalid_size["dimensions"]["height"]["value_m"] = 0.01
    response = client.put(f"/api/rooms/{room_id}/calibration", json=invalid_size)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_DIMENSIONS"

    vision_estimated = _calibration_payload()
    vision_estimated["dimensions"]["width"]["source"] = "vision_estimated"
    response = client.put(f"/api/rooms/{room_id}/calibration", json=vision_estimated)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"

    malformed = client.put(f"/api/rooms/{room_id}/calibration", json={"dimensions": {}})
    assert malformed.status_code == 422
    assert malformed.json()["error"]["code"] == "VALIDATION_ERROR"


def test_asset_traversal_is_rejected(tmp_path: Path) -> None:
    client = _client(tmp_path)
    video_bytes = _make_video_bytes(tmp_path, duration_s=1.2)
    upload = _upload_video(client, video_bytes)
    room_id = upload.json()["room_id"]
    _wait_for_status(client, room_id, {"awaiting_calibration", "failed"})

    # Traversal attempts and room metadata/video files are not served as assets.
    for path in (
        f"/api/rooms/{room_id}/assets/%2e%2e/room.json",
        f"/api/rooms/{room_id}/assets/frames/../../room.json",
    ):
        response = client.get(path)
        assert response.status_code == 404, path
        assert "error" in response.json()

    direct = client.get(f"/api/rooms/{room_id}/assets/room.json")
    assert direct.status_code == 404
    assert direct.json()["error"]["code"] == "ASSET_NOT_FOUND"


def test_cors_allows_local_frontend_origin(tmp_path: Path) -> None:
    client = _client(tmp_path)
    response = client.options(
        "/api/rooms",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
