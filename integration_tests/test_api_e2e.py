"""End-to-end HTTP API integration tests for RoomVision.

Runs the real FastAPI app via TestClient against temporary local storage.
Covers the upload -> video -> vision -> sparse SfM -> awaiting_calibration flow,
manual calibration and scene/GLB generation/reload, and reference calibration
(including deterministic estimation with a synthetic reconstruction seeded
inside temporary room storage).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from helpers import (  # noqa: E402
    approx_dimensions_m,
    calibration_payload,
    make_client,
    make_room_reconstruction,
    reference_payload,
    upload_and_wait,
    upload_video,
    wait_for_status,
    write_reconstruction_file,
)
from app.schemas import VisualAssets, WarningMessage  # noqa: E402


def test_health_and_error_envelope(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/health").json() == {"status": "ok"}

    missing = client.get("/api/rooms/does-not-exist")
    assert missing.status_code == 404
    body = missing.json()
    assert body["error"]["code"] == "ROOM_NOT_FOUND"
    assert body["error"]["message"]


def test_upload_validation_rejects_bad_format_empty_and_oversized(tmp_path: Path) -> None:
    client = make_client(tmp_path)

    bad_ext = upload_video(client, b"hello", filename="video.txt", content_type="text/plain")
    assert bad_ext.status_code == 415
    assert bad_ext.json()["error"]["code"] == "INVALID_VIDEO_FORMAT"

    bad_type = upload_video(client, b"hello", filename="video.mp4", content_type="text/plain")
    assert bad_type.status_code == 415
    assert bad_type.json()["error"]["code"] == "INVALID_VIDEO_FORMAT"

    empty = upload_video(client, b"", filename="video.mp4", content_type="video/mp4")
    assert empty.status_code == 422
    assert empty.json()["error"]["code"] == "VIDEO_UNREADABLE"

    small = make_client(tmp_path / "size-limited", max_video_size_mb=0.001)
    too_large = upload_video(
        small, b"x" * 4096, filename="big.mp4", content_type="video/mp4"
    )
    assert too_large.status_code == 413
    assert too_large.json()["error"]["code"] == "VIDEO_TOO_LARGE"

    rooms_dir = tmp_path / "storage" / "rooms"
    assert not rooms_dir.exists() or list(rooms_dir.iterdir()) == []


def test_corrupt_video_fails_room_and_blocks_mutations(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    upload = upload_video(
        client, b"not a real video", filename="broken.mp4", content_type="video/mp4"
    )
    assert upload.status_code == 201
    room_id = upload.json()["room_id"]

    failed = wait_for_status(client, room_id, {"failed"})
    assert failed["error"]["code"] in {
        "VIDEO_UNREADABLE",
        "VIDEO_PROCESSING_FAILED",
        "NO_USABLE_FRAMES",
    }
    video_stage = next(stage for stage in failed["stages"] if stage["stage"] == "video")
    assert video_stage["status"] == "failed"

    blocked = client.put(f"/api/rooms/{room_id}/calibration", json=calibration_payload())
    assert blocked.status_code == 409
    assert blocked.json()["error"]["code"] == "INVALID_STATE"


def test_real_upload_reaches_awaiting_calibration_and_serves_frames(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    room_id, room = upload_and_wait(client, tmp_path)

    assert room["status"] == "awaiting_calibration", room
    assert room["video"] is not None
    assert room["video"]["duration_s"] > 0
    video_processing = room["video_processing"]
    assert video_processing is not None
    frames = video_processing["extracted_frames"]
    assert len(frames) >= 1
    assert len(video_processing["selected_frames"]) >= 1

    stage_status = {stage["stage"]: stage["status"] for stage in room["stages"]}
    assert stage_status["video"] == "completed"
    # Vision and sparse SfM are non-fatal; whatever their outcome, the room
    # must expose explicit state rather than silently succeeding.
    assert stage_status["vision"] in {"completed", "failed"}
    assert stage_status["reconstruction"] in {"completed", "failed"}
    assert stage_status["estimation"] == "pending"
    assert stage_status["calibration"] == "pending"
    assert stage_status["scene"] == "pending"

    # RoomDetail includes the sparse reconstruction summary.
    assert room["sparse_reconstruction"] is not None
    summary = room["sparse_reconstruction"]
    assert summary["available"] in {True, False}
    assert summary["metrics"]["point_count"] >= 0
    if not summary["available"]:
        assert summary["error"]

    # Frame image is served through the stable asset URL.
    frame = frames[0]
    frame_response = client.get(frame["image"]["url"])
    assert frame_response.status_code == 200
    assert frame_response.headers["content-type"].startswith("image/")
    assert len(frame_response.content) > 0

    # Asset traversal attempts and metadata files are not served.
    for path in (
        f"/api/rooms/{room_id}/assets/%2e%2e/room.json",
        f"/api/rooms/{room_id}/assets/frames/../../room.json",
        f"/api/rooms/{room_id}/assets/room.json",
    ):
        response = client.get(path)
        assert response.status_code == 404, path
        assert "error" in response.json()

    # No user reference has been supplied yet, so no estimate exists.
    assert room["reference_calibration"] is None
    assert room["room_estimation"] is None


def test_manual_calibration_scene_generation_and_glb_reload(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    room_id, room = upload_and_wait(client, tmp_path)
    assert room["status"] == "awaiting_calibration", room

    # Scene generation and downloads require user-confirmed calibration.
    missing_calibration = client.post(f"/api/rooms/{room_id}/scene")
    assert missing_calibration.status_code == 409
    assert missing_calibration.json()["error"]["code"] == "CALIBRATION_REQUIRED"
    assert client.get(f"/api/rooms/{room_id}/scene").status_code == 409
    assert client.get(f"/api/rooms/{room_id}/glb").status_code == 409

    # Invalid dimensions are rejected without persisting.
    bad_size = calibration_payload(height_m=0.01)
    bad_response = client.put(f"/api/rooms/{room_id}/calibration", json=bad_size)
    assert bad_response.status_code == 422
    assert bad_response.json()["error"]["code"] == "INVALID_DIMENSIONS"

    # vision_estimated values are never accepted as confirmed calibration.
    vision_calibration = calibration_payload(source="vision_estimated")
    vision_response = client.put(
        f"/api/rooms/{room_id}/calibration", json=vision_calibration
    )
    assert vision_response.status_code == 422
    assert vision_response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert client.get(f"/api/rooms/{room_id}").json()["calibration"] is None

    # UI enters feet; the API expects meters converted with 1 ft = 0.3048 m.
    calibrate = client.put(
        f"/api/rooms/{room_id}/calibration",
        json=approx_dimensions_m(10.0, 13.0, 8.0),
    )
    assert calibrate.status_code == 200, calibrate.text
    calibrated = calibrate.json()
    assert calibrated["status"] == "awaiting_calibration"
    assert calibrated["calibration"]["dimensions"]["width"]["value_m"] == pytest.approx(
        3.048
    )
    assert calibrated["scene"] is None

    scene_response = client.post(f"/api/rooms/{room_id}/scene")
    assert scene_response.status_code == 200, scene_response.text
    ready = scene_response.json()
    assert ready["status"] == "ready"
    assert ready["scene"]["glb"]["relative_path"] == "scene/room.glb"
    assert ready["scene"]["glb"]["url"] == f"/api/rooms/{room_id}/glb"
    assert ready["scene"]["dimensions"]["length"]["source"] == "user_measured"

    fetched_scene = client.get(f"/api/rooms/{room_id}/scene")
    assert fetched_scene.status_code == 200
    assert fetched_scene.json()["room_id"] == room_id

    glb_response = client.get(f"/api/rooms/{room_id}/glb")
    assert glb_response.status_code == 200
    assert glb_response.headers["content-type"].startswith("model/gltf-binary")
    assert "room.glb" in glb_response.headers.get("content-disposition", "")
    glb_bytes = glb_response.content
    assert glb_bytes[:4] == b"glTF"
    assert len(glb_bytes) == ready["scene"]["glb_size_bytes"]

    glb_path = tmp_path / "downloaded.glb"
    glb_path.write_bytes(glb_bytes)
    loaded = trimesh.load(glb_path, file_type="glb", force="scene")
    assert isinstance(loaded, trimesh.Scene)
    bounds = np.asarray(loaded.bounds)
    assert np.allclose(bounds[0], [0.0, 0.0, 0.0], atol=1e-4)
    assert np.allclose(bounds[1], [3.048, 2.4384, 3.9624], atol=1e-4)
    assert sorted(loaded.geometry.keys()) == sorted(
        ["floor", "ceiling", "wall_x_max", "wall_x_min", "wall_z_max", "wall_z_min"]
    )

    # Recalibration with user_corrected dimensions invalidates the old scene.
    updated = calibration_payload(
        width_m=3.0, length_m=4.0, height_m=2.5, source="user_corrected"
    )
    recalibrated = client.put(f"/api/rooms/{room_id}/calibration", json=updated)
    assert recalibrated.status_code == 200
    assert recalibrated.json()["status"] == "awaiting_calibration"
    assert recalibrated.json()["scene"] is None
    assert recalibrated.json()["calibration"]["dimensions"]["width"]["source"] == "user_corrected"
    assert client.get(f"/api/rooms/{room_id}/scene").status_code == 409
    assert client.get(f"/api/rooms/{room_id}/glb").status_code == 409


def test_reference_calibration_produces_unverified_estimate_not_calibration(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path)
    room_id, room = upload_and_wait(client, tmp_path)
    assert room["status"] == "awaiting_calibration"

    reconstruction, reference = make_room_reconstruction()
    write_reconstruction_file(client, room_id, reconstruction)

    response = client.put(
        f"/api/rooms/{room_id}/reference-calibration",
        json=reference_payload(reference),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "awaiting_calibration"
    assert body["reference_calibration"]["known_length_m"] == pytest.approx(
        reference.known_length_m
    )
    assert body["reference_calibration"]["source"] == "user_measured"
    assert body["sparse_reconstruction"]["scale_calibrated"] is True

    estimation = body["room_estimation"]
    assert estimation is not None
    assert estimation["available"] is True
    assert estimation["error"] is None
    dims = estimation["dimensions"]
    assert dims["width"]["value_m"] == pytest.approx(3.0, abs=0.1)
    assert dims["length"]["value_m"] == pytest.approx(5.0, abs=0.1)
    assert dims["height"]["value_m"] == pytest.approx(2.5, abs=0.1)
    for axis in ("width", "length", "height"):
        assert dims[axis]["source"] == "vision_estimated"
        assert dims[axis]["verified"] is False
        assert dims[axis]["uncertainty_m"] >= 0.0
    assert estimation["scale_calibration"]["reference"]["frame_id"] == reference.frame_id

    estimation_stage = next(
        stage for stage in body["stages"] if stage["stage"] == "estimation"
    )
    assert estimation_stage["status"] == "completed"

    room_dir = tmp_path / "storage" / "rooms" / room_id
    assert (room_dir / "room_estimation.json").is_file()
    calibrated_path = room_dir / "sparse_reconstruction_calibrated.json"
    assert calibrated_path.is_file()

    # Vision estimates never satisfy the scene calibration requirement.
    scene_response = client.post(f"/api/rooms/{room_id}/scene")
    assert scene_response.status_code == 409
    assert scene_response.json()["error"]["code"] == "CALIBRATION_REQUIRED"

    # Manual user-confirmed dimensions still work afterwards.
    manual = client.put(f"/api/rooms/{room_id}/calibration", json=calibration_payload())
    assert manual.status_code == 200, manual.text
    assert manual.json()["status"] == "awaiting_calibration"
    scene = client.post(f"/api/rooms/{room_id}/scene")
    assert scene.status_code == 200, scene.text
    assert scene.json()["status"] == "ready"


def test_invalid_reference_is_rejected_and_previous_reference_preserved(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path)
    room_id, _ = upload_and_wait(client, tmp_path)

    reconstruction, reference = make_room_reconstruction()
    write_reconstruction_file(client, room_id, reconstruction)

    # Invalid reference before any valid one is not persisted.
    bad_first = reference_payload(reference)
    bad_first["frame_id"] = "missing_frame"
    first_bad = client.put(
        f"/api/rooms/{room_id}/reference-calibration", json=bad_first
    )
    assert first_bad.status_code == 422, first_bad.text
    assert first_bad.json()["error"]["code"] == "CALIBRATION_REQUIRED"
    room_before = client.get(f"/api/rooms/{room_id}").json()
    assert room_before["reference_calibration"] is None
    assert room_before["room_estimation"] is None

    first = client.put(
        f"/api/rooms/{room_id}/reference-calibration",
        json=reference_payload(reference),
    )
    assert first.status_code == 200, first.text
    original_reference = first.json()["reference_calibration"]
    original_estimation = first.json()["room_estimation"]

    # Source must be user_measured or user_corrected.
    vision_source = reference_payload(reference)
    vision_source["source"] = "vision_estimated"
    rejected_source = client.put(
        f"/api/rooms/{room_id}/reference-calibration", json=vision_source
    )
    assert rejected_source.status_code == 422
    assert rejected_source.json()["error"]["code"] == "VALIDATION_ERROR"

    # Identical endpoints are rejected by the shared schema.
    identical = reference_payload(reference)
    identical["point_b"] = identical["point_a"]
    rejected_identical = client.put(
        f"/api/rooms/{room_id}/reference-calibration", json=identical
    )
    assert rejected_identical.status_code == 422
    assert rejected_identical.json()["error"]["code"] == "VALIDATION_ERROR"

    # Non-positive known length is rejected.
    zero_length = reference_payload(reference)
    zero_length["known_length_m"] = 0.0
    rejected_zero = client.put(
        f"/api/rooms/{room_id}/reference-calibration", json=zero_length
    )
    assert rejected_zero.status_code == 422
    assert rejected_zero.json()["error"]["code"] == "VALIDATION_ERROR"

    room = client.get(f"/api/rooms/{room_id}").json()
    assert room["reference_calibration"] == original_reference
    assert room["room_estimation"] == original_estimation


def test_reference_calibration_unavailable_and_ambiguous_geometry(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path)
    room_id, _ = upload_and_wait(client, tmp_path)

    reconstruction, reference = make_room_reconstruction()

    # Missing reconstruction artifact -> explicit invalid state.
    room_dir = tmp_path / "storage" / "rooms" / room_id
    (room_dir / "sparse_reconstruction.json").unlink(missing_ok=True)
    missing = client.put(
        f"/api/rooms/{room_id}/reference-calibration",
        json=reference_payload(reference),
    )
    assert missing.status_code == 409
    assert missing.json()["error"]["code"] == "INVALID_STATE"

    # Explicitly unavailable reconstruction artifact -> invalid state.
    unavailable = reconstruction.model_copy(
        update={"available": False, "error": "synthetic unavailable reconstruction"}
    )
    write_reconstruction_file(client, room_id, unavailable)
    rejected = client.put(
        f"/api/rooms/{room_id}/reference-calibration",
        json=reference_payload(reference),
    )
    assert rejected.status_code == 409
    assert rejected.json()["error"]["code"] == "INVALID_STATE"

    # Valid reference but ambiguous geometry (only floor/ceiling planes):
    # 200 with available=false and failed estimation stage; manual fallback works.
    partial, partial_reference = make_room_reconstruction(
        include_planes=("floor", "ceiling")
    )
    write_reconstruction_file(client, room_id, partial)
    response = client.put(
        f"/api/rooms/{room_id}/reference-calibration",
        json=reference_payload(partial_reference),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "awaiting_calibration"
    assert body["reference_calibration"] is not None
    assert body["room_estimation"]["available"] is False
    assert body["room_estimation"]["dimensions"] is None
    assert body["room_estimation"]["error"]
    estimation_stage = next(
        stage for stage in body["stages"] if stage["stage"] == "estimation"
    )
    assert estimation_stage["status"] == "failed"
    assert estimation_stage["error"]["code"] == "ROOM_ESTIMATION_FAILED"

    manual = client.put(f"/api/rooms/{room_id}/calibration", json=calibration_payload())
    assert manual.status_code == 200, manual.text
    scene = client.post(f"/api/rooms/{room_id}/scene")
    assert scene.status_code == 200, scene.text


def test_reference_calibration_rejected_on_failed_room(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    upload = upload_video(
        client, b"not a real video", filename="broken.mp4", content_type="video/mp4"
    )
    room_id = upload.json()["room_id"]
    wait_for_status(client, room_id, {"failed"})
    response = client.put(
        f"/api/rooms/{room_id}/reference-calibration",
        json={
            "frame_id": "frame_0001",
            "point_a": {"x_px": 10, "y_px": 10},
            "point_b": {"x_px": 100, "y_px": 100},
            "known_length_m": 1.0,
            "source": "user_measured",
        },
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "INVALID_STATE"


def test_vision_failure_is_non_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.orchestrator as orchestrator

    def failing_vision(video_result, room_id, room_dir):
        warning = WarningMessage(
            code="VISUAL_PROCESSING_FAILED",
            message="synthetic vision failure",
            stage="vision",
        )
        return VisualAssets(
            room_id=room_id,
            available=False,
            panoramas=[],
            wall_candidates=[],
            warnings=[warning],
            error=warning.message,
        )

    monkeypatch.setattr(orchestrator, "process_visual_assets", failing_vision)
    client = make_client(tmp_path)
    room_id, room = upload_and_wait(client, tmp_path)

    assert room["status"] == "awaiting_calibration", room
    vision_stage = next(stage for stage in room["stages"] if stage["stage"] == "vision")
    assert vision_stage["status"] == "failed"
    assert room["visual_assets"]["available"] is False
    assert room["visual_assets"]["error"] == "synthetic vision failure"

    # Geometry still works with fallback materials.
    calibration = client.put(
        f"/api/rooms/{room_id}/calibration", json=calibration_payload()
    )
    assert calibration.status_code == 200, calibration.text
    scene = client.post(f"/api/rooms/{room_id}/scene")
    assert scene.status_code == 200, scene.text
    assert scene.json()["status"] == "ready"


def test_reconstruction_failure_is_non_fatal_and_blocks_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.orchestrator as orchestrator

    def failing_reconstruction(*args, **kwargs):
        raise RuntimeError("synthetic SfM failure")

    monkeypatch.setattr(orchestrator, "reconstruct_sparse_scene", failing_reconstruction)
    client = make_client(tmp_path)
    room_id, room = upload_and_wait(client, tmp_path)

    assert room["status"] == "awaiting_calibration", room
    reconstruction_stage = next(
        stage for stage in room["stages"] if stage["stage"] == "reconstruction"
    )
    assert reconstruction_stage["status"] == "failed"
    assert reconstruction_stage["error"]["code"] == "RECONSTRUCTION_FAILED"
    assert room["sparse_reconstruction"]["available"] is False

    _, reference = make_room_reconstruction()
    reference_response = client.put(
        f"/api/rooms/{room_id}/reference-calibration",
        json=reference_payload(reference),
    )
    assert reference_response.status_code == 409
    assert reference_response.json()["error"]["code"] == "INVALID_STATE"

    # Manual dimensions and scene generation remain available.
    manual = client.put(f"/api/rooms/{room_id}/calibration", json=calibration_payload())
    assert manual.status_code == 200, manual.text
    scene = client.post(f"/api/rooms/{room_id}/scene")
    assert scene.status_code == 200, scene.text


def test_cors_allows_local_frontend_origin(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.options(
        "/api/rooms",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
