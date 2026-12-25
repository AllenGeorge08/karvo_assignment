"""Shared helpers for RoomVision end-to-end API integration tests.

All helpers operate only on temporary local storage and generate their own
synthetic video / reconstruction fixtures. They do not modify backend code or
depend on backend/tests.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.schemas import (  # noqa: E402
    CameraIntrinsics,
    CameraPose,
    MeasurementSource,
    PixelPoint,
    PointObservation,
    ReconstructionPoint,
    ReferenceCalibration,
    RoomDetail,
    SparseReconstructionMetrics,
    SparseReconstructionResult,
    SparseReconstructionSummary,
)

FRAME_REF = "frame_0001"
FRAME_OTHER = "frame_0002"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
ENDPOINT_OBS_A = (220.0, 340.0)
ENDPOINT_OBS_B = (900.0, 180.0)


def make_client(tmp_path: Path, **overrides) -> TestClient:
    settings = Settings(storage_dir=tmp_path / "storage", **overrides)
    app = create_app(settings)
    return TestClient(app)


def moving_frame(index: int, size: tuple[int, int] = (320, 240)) -> np.ndarray:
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


def make_video_bytes(tmp_path: Path, *, duration_s: float = 1.0) -> bytes:
    """Write a short MJPG walkthrough-style clip and return its bytes."""
    video_path = tmp_path / "walkthrough.avi"
    fps = 10.0
    size = (320, 240)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened(), "OpenCV MJPG VideoWriter failed to open"
    try:
        for index in range(max(1, int(round(duration_s * fps)))):
            writer.write(moving_frame(index))
    finally:
        writer.release()
    data = video_path.read_bytes()
    assert len(data) > 0
    return data


def upload_video(
    client: TestClient,
    data: bytes,
    filename: str = "walkthrough.avi",
    content_type: str = "video/x-msvideo",
):
    return client.post("/api/rooms", files={"video": (filename, data, content_type)})


def wait_for_status(
    client: TestClient,
    room_id: str,
    expected: set[str],
    timeout_s: float = 30.0,
) -> dict:
    deadline = time.monotonic() + timeout_s
    last: dict = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/rooms/{room_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in expected:
            return last
        time.sleep(0.05)
    raise AssertionError(
        f"Room {room_id} did not reach {expected}; last status={last.get('status')}"
    )


def upload_and_wait(client: TestClient, tmp_path: Path, **kwargs) -> tuple[str, dict]:
    data = kwargs.pop("data", None)
    if data is None:
        data = make_video_bytes(tmp_path, duration_s=1.0)
    response = upload_video(client, data, **kwargs)
    assert response.status_code == 201, response.text
    room_id = response.json()["room_id"]
    room = wait_for_status(client, room_id, {"awaiting_calibration", "failed"})
    return room_id, room


def calibration_payload(
    width_m: float = 3.0,
    length_m: float = 4.0,
    height_m: float = 2.5,
    source: str = "user_measured",
) -> dict:
    return {
        "dimensions": {
            "width": {"value_m": width_m, "source": source, "note": None},
            "length": {"value_m": length_m, "source": source, "note": None},
            "height": {"value_m": height_m, "source": source, "note": None},
        },
        "reference_measurement": None,
    }


def _intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        width_px=FRAME_WIDTH,
        height_px=FRAME_HEIGHT,
        fx_px=900.0,
        fy_px=900.0,
        cx_px=FRAME_WIDTH / 2.0,
        cy_px=FRAME_HEIGHT / 2.0,
        assumed_horizontal_fov_deg=65.0,
        note="synthetic pinhole intrinsics",
    )


def _identity_rotation() -> list[list[float]]:
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _default_cameras() -> list[CameraPose]:
    return [
        CameraPose(
            frame_id=FRAME_REF,
            rotation=_identity_rotation(),
            translation=(0.0, 0.0, 0.0),
            inlier_count=100,
        ),
        CameraPose(
            frame_id=FRAME_OTHER,
            rotation=_identity_rotation(),
            translation=(0.2, 0.0, 0.1),
            inlier_count=80,
        ),
    ]


def _plane_patch(
    *,
    center: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    normal: np.ndarray,
    count: int,
    rng: np.random.Generator,
    noise_m: float,
) -> np.ndarray:
    a = rng.uniform(-0.5, 0.5, size=(count, 1))
    b = rng.uniform(-0.5, 0.5, size=(count, 1))
    points = center + a * u_axis + b * v_axis
    if noise_m > 0.0:
        points = points + rng.normal(0.0, noise_m, size=count)[:, None] * normal
    return points


def _room_plane_patches(
    *,
    width: float,
    length: float,
    height: float,
    points_per_plane: int,
    noise_m: float,
    rng: np.random.Generator,
    include_planes: tuple[str, ...],
) -> list[np.ndarray]:
    center = np.array([width / 2.0, height / 2.0, length / 2.0], dtype=np.float64)
    x_axis = np.array([width, 0.0, 0.0], dtype=np.float64)
    y_axis = np.array([0.0, height, 0.0], dtype=np.float64)
    z_axis = np.array([0.0, 0.0, length], dtype=np.float64)
    specs = {
        "floor": (
            center - np.array([0.0, height / 2.0, 0.0]),
            x_axis,
            z_axis,
            np.array([0.0, 1.0, 0.0]),
        ),
        "ceiling": (
            center + np.array([0.0, height / 2.0, 0.0]),
            x_axis,
            z_axis,
            np.array([0.0, 1.0, 0.0]),
        ),
        "xmin": (
            center - np.array([width / 2.0, 0.0, 0.0]),
            y_axis,
            z_axis,
            np.array([1.0, 0.0, 0.0]),
        ),
        "xmax": (
            center + np.array([width / 2.0, 0.0, 0.0]),
            y_axis,
            z_axis,
            np.array([1.0, 0.0, 0.0]),
        ),
        "zmin": (
            center - np.array([0.0, 0.0, length / 2.0]),
            x_axis,
            y_axis,
            np.array([0.0, 0.0, 1.0]),
        ),
        "zmax": (
            center + np.array([0.0, 0.0, length / 2.0]),
            x_axis,
            y_axis,
            np.array([0.0, 0.0, 1.0]),
        ),
    }
    patches: list[np.ndarray] = []
    for name in include_planes:
        plane_center, u_axis, v_axis, normal = specs[name]
        patches.append(
            _plane_patch(
                center=plane_center,
                u_axis=u_axis,
                v_axis=v_axis,
                normal=normal,
                count=points_per_plane,
                rng=rng,
                noise_m=noise_m,
            )
        )
    return patches


def make_room_reconstruction(
    *,
    width: float = 3.0,
    length: float = 5.0,
    height: float = 2.5,
    model_scale: float = 0.37,
    noise_m: float = 0.008,
    points_per_plane: int = 100,
    outlier_count: int = 15,
    include_planes: tuple[str, ...] = (
        "floor",
        "ceiling",
        "xmin",
        "xmax",
        "zmin",
        "zmax",
    ),
    seed: int = 11,
    frame_id: str = FRAME_REF,
) -> tuple[SparseReconstructionResult, ReferenceCalibration]:
    """Build a deterministic synthetic room point cloud and two-point reference.

    The cloud is deliberately scaled by ``model_scale`` in arbitrary SfM units;
    the known reference length is in meters so estimation must recover the scale.
    """
    rng = np.random.default_rng(seed)
    patches = _room_plane_patches(
        width=width,
        length=length,
        height=height,
        points_per_plane=points_per_plane,
        noise_m=noise_m,
        rng=rng,
        include_planes=include_planes,
    )
    meter_cloud = np.vstack(patches) if patches else np.zeros((0, 3), dtype=np.float64)

    endpoint_a_m = np.array([0.15 * width, 0.0, 0.20 * length], dtype=np.float64)
    endpoint_b_m = np.array([0.80 * width, 0.0, 0.75 * length], dtype=np.float64)
    known_length_m = float(np.linalg.norm(endpoint_b_m - endpoint_a_m))

    if outlier_count > 0:
        low = np.array([-1.0, -1.0, -1.0])
        high = np.array([width + 1.0, height + 1.0, length + 1.0])
        outliers = rng.uniform(low, high, size=(outlier_count, 3))
        meter_cloud = np.vstack([meter_cloud, outliers])

    meter_points_all = np.vstack([meter_cloud, endpoint_a_m, endpoint_b_m])
    model_points = (meter_points_all * model_scale).astype(np.float64)

    points: list[ReconstructionPoint] = []
    observations: list[PointObservation] = []
    for index, xyz in enumerate(model_points, start=1):
        points.append(
            ReconstructionPoint(
                point_id=f"p{index:06d}",
                xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
            )
        )
    endpoint_a_id = f"p{len(model_points) - 1:06d}"
    endpoint_b_id = f"p{len(model_points):06d}"
    observations.append(
        PointObservation(
            frame_id=frame_id,
            point_id=endpoint_a_id,
            x_px=ENDPOINT_OBS_A[0],
            y_px=ENDPOINT_OBS_A[1],
            reprojection_error_px=0.5,
        )
    )
    observations.append(
        PointObservation(
            frame_id=frame_id,
            point_id=endpoint_b_id,
            x_px=ENDPOINT_OBS_B[0],
            y_px=ENDPOINT_OBS_B[1],
            reprojection_error_px=0.6,
        )
    )

    reference = ReferenceCalibration(
        frame_id=frame_id,
        point_a=PixelPoint(
            x_px=ENDPOINT_OBS_A[0] + 1.5, y_px=ENDPOINT_OBS_A[1] - 0.75
        ),
        point_b=PixelPoint(
            x_px=ENDPOINT_OBS_B[0] - 1.0, y_px=ENDPOINT_OBS_B[1] + 0.5
        ),
        known_length_m=known_length_m,
        source=MeasurementSource.USER_MEASURED,
        label="synthetic floor reference",
    )

    cameras = _default_cameras()
    reconstruction = SparseReconstructionResult(
        room_id="room-synthetic",
        available=True,
        intrinsics=_intrinsics(),
        registered_frame_ids=[FRAME_REF, FRAME_OTHER],
        cameras=cameras,
        points=points,
        observations=observations,
        metrics=SparseReconstructionMetrics(
            registered_frames=len(cameras),
            point_count=len(points),
            observation_count=len(observations),
            mean_reprojection_error_px=0.55,
            median_reprojection_error_px=0.5,
        ),
        scale_calibrated=False,
        warnings=[],
        error=None,
    )
    return reconstruction, reference


def write_reconstruction_file(
    client: TestClient,
    room_id: str,
    reconstruction: SparseReconstructionResult,
) -> SparseReconstructionResult:
    """Seed sparse_reconstruction.json into temporary room storage and sync summary."""
    store = client.app.state.store
    stored = reconstruction.model_copy(update={"room_id": room_id})
    room_dir = store.room_dir(room_id)
    (room_dir / "sparse_reconstruction.json").write_text(
        stored.model_dump_json(indent=2), encoding="utf-8"
    )
    with store.room_lock(room_id):
        room: RoomDetail = store.load_room(room_id)
        room.sparse_reconstruction = SparseReconstructionSummary.from_result(stored)
        store.save_room(room)
    return stored


def reference_payload(reference: ReferenceCalibration) -> dict:
    return reference.model_dump(mode="json")


def distance_feet_to_meters(feet: float) -> float:
    return feet * 0.3048


def approx_dimensions_m(width_ft: float, length_ft: float, height_ft: float) -> dict:
    return calibration_payload(
        width_m=distance_feet_to_meters(width_ft),
        length_m=distance_feet_to_meters(length_ft),
        height_m=distance_feet_to_meters(height_ft),
    )
