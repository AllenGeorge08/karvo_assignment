# RoomVision Architecture & Shared Contracts

Source of truth for scope and frozen decisions: `AGENTS.MD`.

## Frozen Architecture Decisions

- Backend: Python + FastAPI
- Video: FFmpeg + OpenCV
- Geometry: NumPy + Trimesh
- Frontend: React + TypeScript
- Viewer: Three.js + React Three Fiber + Drei
- Export: GLB
- Storage: Local filesystem
- Deployment: Docker Compose
- Rectangular rooms only
- Textured 3D mesh as primary representation
- Assisted measurement calibration
- Meters internally, feet in the UI
- CPU-only; no paid inference APIs; no mandatory external AI models
- Coordinates: X = width, Y = height, Z = length, origin = floor-level room corner

All shared schemas live in `backend/app/schemas/`. Agents must import and reuse these
Pydantic models and must not redefine or edit them without lead approval.

---

## Repository Structure

Current scaffold:

```
karvo_assignment/
├── AGENTS.MD
├── opencode.jsonc
├── architecture.md
├── backend/
│   └── app/
│       ├── __init__.py
│       └── schemas/
│           ├── __init__.py
│           ├── common.py
│           ├── video.py
│           ├── vision.py
│           ├── geometry.py
│           └── room.py
├── frontend/                  # Empty (to be implemented)
├── storage/                   # Empty runtime storage
└── .opencode/skills/
    ├── video-processing/SKILL.md
    ├── visual-reconstruction/SKILL.md
    ├── room-geometry/SKILL.md
    ├── threejs-viewer/SKILL.md
    └── quality-assurance/SKILL.md
```

---

## Shared Pydantic Schemas

All models are exported from `app.schemas`. `model_config = ConfigDict(extra="forbid")`
is used on contracts to catch unexpected fields early.

### `common.py`

#### Measurement provenance

```python
class MeasurementSource(str, Enum):
    VISION_ESTIMATED = "vision_estimated"
    USER_MEASURED = "user_measured"
    USER_CORRECTED = "user_corrected"

class DimensionMeasurement(BaseModel):
    value_m: float            # > 0, finite
    source: MeasurementSource
    note: str | None = None
```

Every measurement preserves its source. Never invent measurements, confidence scores,
or relabel one source as another.

#### Asset reference

```python
class AssetRef(BaseModel):
    relative_path: str  # relative to storage/rooms/{room_id}/
    url: str            # API-relative URL
```

Example:
- `relative_path`: `frames/frame_0001.jpg`
- `url`: `/api/rooms/{room_id}/assets/frames/frame_0001.jpg`

This keeps local filesystem details out of the frontend contract.

#### Coordinate and surface IDs

```python
class DimensionAxis(str, Enum):
    WIDTH = "width"
    LENGTH = "length"
    HEIGHT = "height"

class WallId(str, Enum):
    FLOOR = "floor"
    CEILING = "ceiling"
    WALL_X_MIN = "wall_x_min"
    WALL_X_MAX = "wall_x_max"
    WALL_Z_MIN = "wall_z_min"
    WALL_Z_MAX = "wall_z_max"
```

Wall IDs are coordinate-based (not compass labels) to remain unambiguous.

#### Processing states

```python
class RoomStatus(str, Enum):
    UPLOADED = "uploaded"
    PROCESSING_VIDEO = "processing_video"
    PROCESSING_VISION = "processing_vision"
    AWAITING_CALIBRATION = "awaiting_calibration"
    GENERATING_SCENE = "generating_scene"
    READY = "ready"
    FAILED = "failed"

class StageName(str, Enum):
    VIDEO = "video"
    VISION = "vision"
    RECONSTRUCTION = "reconstruction"  # CPU-only sparse SfM
    ESTIMATION = "estimation"          # reference calibration + room estimate
    CALIBRATION = "calibration"
    SCENE = "scene"

class StageStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"

class StageState(BaseModel):
    stage: StageName
    status: StageStatus
    message: str | None = None
    warnings: list[WarningMessage] = []
    error: ErrorDetail | None = None

class ProcessingState(BaseModel):
    room_id: str
    status: RoomStatus
    stages: list[StageState] = []
    warnings: list[WarningMessage] = []
    error: ErrorDetail | None = None
    updated_at: datetime
```

#### Errors and warnings

```python
class ErrorCode(str, Enum):
    VALIDATION_ERROR = "VALIDATION_ERROR"
    INVALID_VIDEO_FORMAT = "INVALID_VIDEO_FORMAT"
    VIDEO_TOO_LARGE = "VIDEO_TOO_LARGE"
    VIDEO_UNREADABLE = "VIDEO_UNREADABLE"
    VIDEO_PROCESSING_FAILED = "VIDEO_PROCESSING_FAILED"
    NO_USABLE_FRAMES = "NO_USABLE_FRAMES"
    VISUAL_PROCESSING_FAILED = "VISUAL_PROCESSING_FAILED"
    RECONSTRUCTION_FAILED = "RECONSTRUCTION_FAILED"
    ROOM_NOT_FOUND = "ROOM_NOT_FOUND"
    ASSET_NOT_FOUND = "ASSET_NOT_FOUND"
    INVALID_STATE = "INVALID_STATE"
    CALIBRATION_REQUIRED = "CALIBRATION_REQUIRED"
    INVALID_DIMENSIONS = "INVALID_DIMENSIONS"
    REFERENCE_CALIBRATION_FAILED = "REFERENCE_CALIBRATION_FAILED"
    ROOM_ESTIMATION_FAILED = "ROOM_ESTIMATION_FAILED"
    SCENE_GENERATION_FAILED = "SCENE_GENERATION_FAILED"
    GLB_EXPORT_FAILED = "GLB_EXPORT_FAILED"
    INTERNAL_ERROR = "INTERNAL_ERROR"

class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str
    details: dict[str, Any] | None = None

class ErrorResponse(BaseModel):
    error: ErrorDetail

class WarningMessage(BaseModel):
    code: str            # non-fatal; string-based for extensibility
    message: str
    stage: str | None = None
```

Non-fatal warning codes used by the pipeline include:
`VISUAL_ASSETS_UNAVAILABLE`, `PANORAMA_STITCHING_FAILED`,
`INSUFFICIENT_FRAME_OVERLAP`, `LOW_TEXTURE_SCENE`,
`NO_REFERENCE_MEASUREMENT`, `TEXTURE_FALLBACK_USED`.

---

### `video.py`

Output contract of the video pipeline:

```python
class VideoMetadata(BaseModel):
    filename: str
    content_type: str | None = None
    size_bytes: int
    duration_s: float
    width: int
    height: int
    fps: float
    codec: str | None = None

class ExtractedFrame(BaseModel):
    frame_id: str
    timestamp_s: float
    image: AssetRef
    width: int
    height: int
    blur_score: float  # Laplacian variance; higher means sharper

class VideoProcessingResult(BaseModel):
    room_id: str
    video: VideoMetadata
    extracted_frames: list[ExtractedFrame] = []
    selected_frames: list[ExtractedFrame] = []
    warnings: list[WarningMessage] = []
```

`extracted_frames` are all sampled frames; `selected_frames` are the keyframes passed to
vision. Frame timestamps and source references are preserved.

---

### `vision.py`

Output contract of the visual reconstruction service:

```python
class PanoramaAsset(BaseModel):
    panorama_id: str
    image: AssetRef
    width: int
    height: int
    source_frame_ids: list[str]  # non-empty

class WallImageCandidate(BaseModel):
    candidate_id: str
    frame_id: str
    wall: WallId | None = None  # None unless orientation is genuinely established
    image: AssetRef
    note: str | None = None

class VisualAssets(BaseModel):
    room_id: str
    available: bool
    panoramas: list[PanoramaAsset] = []
    wall_candidates: list[WallImageCandidate] = []
    warnings: list[WarningMessage] = []
    error: str | None = None
```

Rules:
- A panorama is a best-effort 2D asset, never labeled as a 3D reconstruction.
- Vision must not invent wall orientation.
- Vision failure is non-fatal: `available=false` plus warnings/error must not block
  geometry generation.

---

### `reconstruction.py`

Assisted reconstruction, reference calibration and estimation contracts:

```python
class PixelPoint(BaseModel):
    x_px: float
    y_px: float

class ReferenceCalibration(BaseModel):
    frame_id: str
    point_a: PixelPoint
    point_b: PixelPoint
    known_length_m: float       # > 0; backend/API always meters
    source: MeasurementSource   # user_measured or user_corrected only
    label: str | None = None

class CameraIntrinsics(BaseModel):
    width_px: int
    height_px: int
    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    assumed_horizontal_fov_deg: float
    note: str | None = None

class CameraPose(BaseModel):
    frame_id: str
    rotation: list[list[float]]   # 3x3 world-to-camera
    translation: tuple[float, float, float]
    inlier_count: int | None = None

class ReconstructionPoint(BaseModel):
    point_id: str
    xyz: tuple[float, float, float]  # arbitrary units until scaled

class PointObservation(BaseModel):
    frame_id: str
    point_id: str
    x_px: float
    y_px: float
    reprojection_error_px: float | None = None

class SparseReconstructionMetrics(BaseModel):
    registered_frames: int
    point_count: int
    observation_count: int
    mean_reprojection_error_px: float | None = None
    median_reprojection_error_px: float | None = None

class SparseReconstructionResult(BaseModel):
    room_id: str
    available: bool
    intrinsics: CameraIntrinsics | None = None
    registered_frame_ids: list[str] = []
    cameras: list[CameraPose] = []
    points: list[ReconstructionPoint] = []
    observations: list[PointObservation] = []
    metrics: SparseReconstructionMetrics
    scale_calibrated: bool = False
    warnings: list[WarningMessage] = []
    error: str | None = None

class SparseReconstructionSummary(BaseModel):
    # compact status embedded in RoomDetail; full cloud stored on disk
    room_id: str
    available: bool
    registered_frame_ids: list[str] = []
    metrics: SparseReconstructionMetrics
    scale_calibrated: bool = False
    warnings: list[WarningMessage] = []
    error: str | None = None

class ScaleCalibrationRecord(BaseModel):
    reference: ReferenceCalibration
    scale_factor: float
    unscaled_distance: float
    matched_point_ids: tuple[str, str]
    endpoint_match_errors_px: tuple[float, float]

class PlaneEstimate(BaseModel):
    normal: tuple[float, float, float]
    offset: float
    inlier_count: int
    rms_residual_m: float
    role: str | None = None

class DimensionEstimate(BaseModel):
    value_m: float                         # > 0
    source: Literal["vision_estimated"]
    uncertainty_m: float
    verified: Literal[False] = False
    note: str | None = None

class EstimatedRoomDimensions(BaseModel):
    width: DimensionEstimate
    length: DimensionEstimate
    height: DimensionEstimate

class RoomEstimationResult(BaseModel):
    room_id: str
    available: bool
    dimensions: EstimatedRoomDimensions | None = None
    scale_calibration: ScaleCalibrationRecord | None = None
    planes: list[PlaneEstimate] = []
    points_total: int = 0
    points_used: int = 0
    warnings: list[WarningMessage] = []
    error: str | None = None
```

Rules:
- SfM output is unscaled in arbitrary units; no metric values are invented.
- A single `ReferenceCalibration` gives one scale factor; it never establishes all
  three dimensions and never marks an estimate as user-verified.
- `RoomEstimationResult.available=false` means no defensible estimate was produced;
  callers fall back to manual user-confirmed dimensions.
- Estimated dimensions are always `vision_estimated` and `verified=false`, with
  explicit plane-residual uncertainty.

---

### `geometry.py`

Calibration and scene contracts:

```python
class RoomDimensions(BaseModel):
    width: DimensionMeasurement
    length: DimensionMeasurement
    height: DimensionMeasurement

class ReferenceMeasurement(BaseModel):
    axis: DimensionAxis
    value_m: float
    source: MeasurementSource
    label: str | None = None
    # validator: source must be user_measured or user_corrected

class CalibrationRequest(BaseModel):
    dimensions: RoomDimensions
    reference_measurement: ReferenceMeasurement | None = None
    # validator: all three dimensions must be user_measured or user_corrected

class RoomScene(BaseModel):
    room_id: str
    dimensions: RoomDimensions
    reference_measurement: ReferenceMeasurement | None = None
    wall_textures: dict[WallId, AssetRef] = {}
    glb: AssetRef
    glb_size_bytes: int
    generated_at: datetime
    warnings: list[WarningMessage] = []
```

Calibration integrity rules:
- All three dimensions (width, length, height) require explicit user confirmation.
- A single reference measurement is stored as calibration context and is never
  automatically extrapolated into all room dimensions.
- `vision_estimated` values are rejected as confirmed calibration dimensions; accepting a
  visual estimate means the user confirms it as `user_measured` or `user_corrected`.
- Measurements are stored in meters. The frontend converts to/from feet for display and
  input.

---

### `room.py`

API-level room state contracts:

```python
class RoomDetail(ProcessingState):
    created_at: datetime
    video: VideoMetadata | None = None
    video_processing: VideoProcessingResult | None = None
    visual_assets: VisualAssets | None = None
    sparse_reconstruction: SparseReconstructionSummary | None = None
    reference_calibration: ReferenceCalibration | None = None
    room_estimation: RoomEstimationResult | None = None
    calibration: CalibrationRequest | None = None
    scene: RoomScene | None = None

class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
```

`RoomDetail` inherits `ProcessingState` so `status`, `stages`, `warnings`, `error`, and
`updated_at` have a single definition.

---

## API Contracts

Base path: `/api`. All non-2xx responses use `ErrorResponse`.

| Method | Path | Request | Success response | Main errors |
|---|---|---|---|---|
| `GET` | `/api/health` | — | `HealthResponse` | — |
| `POST` | `/api/rooms` | `multipart/form-data` field `video` | `201 RoomDetail` (`status=processing_video`, background processing starts) | 413 `VIDEO_TOO_LARGE`, 415 `INVALID_VIDEO_FORMAT`, 422 `VIDEO_UNREADABLE`, 422 `VALIDATION_ERROR` |
| `GET` | `/api/rooms/{room_id}` | — | `200 RoomDetail` | 404 `ROOM_NOT_FOUND` |
| `GET` | `/api/rooms/{room_id}/status` | — | `200 ProcessingState` | 404 `ROOM_NOT_FOUND` |
| `GET` | `/api/rooms/{room_id}/assets/{relative_path:path}` | — | `200` file bytes | 404 `ASSET_NOT_FOUND` (must reject path traversal) |
| `PUT` | `/api/rooms/{room_id}/reference-calibration` | `ReferenceCalibration` | `200 RoomDetail` (reference saved, `room_estimation` populated; `available=false` is still 200) | 404 `ROOM_NOT_FOUND`, 409 `INVALID_STATE` (state or reconstruction unavailable), 422 `CALIBRATION_REQUIRED`/`VALIDATION_ERROR`/`INVALID_DIMENSIONS` (reference rejected and not persisted) |
| `PUT` | `/api/rooms/{room_id}/calibration` | `CalibrationRequest` | `200 RoomDetail` (`status=awaiting_calibration`, previous scene invalidated) | 404 `ROOM_NOT_FOUND`, 409 `INVALID_STATE`, 422 `INVALID_DIMENSIONS`, 422 `VALIDATION_ERROR` |
| `POST` | `/api/rooms/{room_id}/scene` | empty body | `200 RoomDetail` or `RoomScene` after generation (`status=ready`) | 404 `ROOM_NOT_FOUND`, 409 `CALIBRATION_REQUIRED`, 409 `INVALID_STATE`, 500 `SCENE_GENERATION_FAILED`, 500 `GLB_EXPORT_FAILED` |
| `GET` | `/api/rooms/{room_id}/scene` | — | `200 RoomScene` | 404 `ROOM_NOT_FOUND`, 409 `INVALID_STATE` if not ready |
| `GET` | `/api/rooms/{room_id}/glb` | — | `200 model/gltf-binary` attachment `room.glb` | 404 `ROOM_NOT_FOUND`, 409 `INVALID_STATE` if no scene |

### Asset URL Convention

- Frames: `/api/rooms/{room_id}/assets/frames/frame_0001.jpg`
- Vision assets: `/api/rooms/{room_id}/assets/vision/...`
- GLB download URL in `RoomScene.glb.url`: `/api/rooms/{room_id}/glb`
- GLB storage path: `scene/room.glb`

### Storage Layout

```
storage/rooms/{room_id}/
  room.json                                # persisted RoomDetail state
  video.<ext>
  frames/
  vision/
  sparse_reconstruction.json               # unscaled SfM result (arbitrary units)
  sparse_reconstruction_calibrated.json    # scaled by latest valid reference
  room_estimation.json                     # latest RoomEstimationResult
  scene/room.glb
  scene/textures/                          # optional wall textures
```

### Service Boundaries

- Video service consumes the uploaded video path and returns `VideoProcessingResult`.
- Vision service consumes `selected_frames` from `VideoProcessingResult` and returns
  `VisualAssets`.
- Sparse SfM service consumes keyframes and returns `SparseReconstructionResult`
  (unscaled). Its failure is non-fatal; the room still reaches
  `awaiting_calibration` with manual dimensions available.
- Reference calibration/estimation consumes an unscaled reconstruction and one
  `ReferenceCalibration`; it computes one scale factor and returns
  `RoomEstimationResult`. No estimation is run without a valid reference.
- Geometry service consumes `CalibrationRequest` plus optional `VisualAssets`/frame
  references and returns `RoomScene`, having written and reload-validated the GLB.
- Frontend consumes only these HTTP contracts; API calls stay outside presentation
  components. No hardcoded room measurements.

---

## Processing States and Error Handling

### State Machine

```
uploaded
  -> processing_video
  -> processing_vision
  -> awaiting_calibration
  -> generating_scene
  -> ready
```

Any fatal failure moves the room to `failed` with `error: ErrorDetail`.
`GET /api/rooms/{room_id}/status` exposes `stages[]` with
`pending | processing | completed | failed | skipped` so a vision failure can be
reported without stalling the room.

### Transition Rules

- Vision failure, insufficient overlap, or low texture: vision stage fails/completes with
  warnings, `visual_assets.available=false`; room still advances to
  `awaiting_calibration`; geometry uses neutral fallback materials.
- Sparse reconstruction failure: reconstruction stage fails with
  `RECONSTRUCTION_FAILED`; room still advances to `awaiting_calibration`; reference
  calibration is rejected with `409 INVALID_STATE` and manual dimensions remain.
- Reference calibration: allowed in `awaiting_calibration` or `ready`. Invalid
  references are rejected and never persisted. A valid reference reruns estimation;
  an unavailable estimate is reported as `room_estimation.available=false` with an
  `estimation` stage failure (`ROOM_ESTIMATION_FAILED`) without blocking manual
  calibration. Estimates never satisfy the scene calibration requirement.
- Corrupt video or no usable frames: room becomes `failed` with `VIDEO_UNREADABLE` or
  `NO_USABLE_FRAMES`.
- `PUT /calibration` is allowed in `awaiting_calibration` or `ready`. It clears the
  previous scene and returns to `awaiting_calibration`.
- `POST /scene` requires calibration; allowed in `awaiting_calibration` (or `ready` to
  regenerate) and moves through `generating_scene` to `ready` or `failed`.
- Invalid actions return `409 INVALID_STATE` rather than silently mutating state.

### HTTP Mapping

- 404: missing room or asset
- 409: wrong state or calibration required
- 413: video too large
- 415: unsupported video format
- 422: validation errors, invalid dimensions, unreadable video
- 500: unexpected processing/export failure

---

## Dependencies and Environment Requirements

### System

- Python 3.11+ (3.12 verified locally)
- FFmpeg binary
- Node.js 20+ for frontend
- No GPU, no external model downloads, no API keys
- CPU-only execution

### Backend Python

- `fastapi`
- `uvicorn[standard]`
- `pydantic>=2.7,<3`
- `python-multipart`
- `numpy`
- `opencv-python-headless`
- `trimesh`
- `pillow`
- Tests: `pytest`, `httpx`

### Frontend

- `react`, `react-dom`
- `typescript`, `vite`
- `three`, `@react-three/fiber`, `@react-three/drei`
- Tests: Vitest / Testing Library as needed

### Runtime Configuration (environment variables)

- `STORAGE_DIR=./storage`
- `MAX_VIDEO_SIZE_MB`
- `FRAME_INTERVAL_S`
- `MAX_FRAME_WIDTH`
- `MAX_KEYFRAMES`
- `ASSUMED_HORIZONTAL_FOV_DEG` (default `65.0`, passed to sparse SfM intrinsics)
- `CORS_ORIGINS` (for local Vite development server)

### Docker

- Backend image based on `python:3.12-slim` with `ffmpeg`
- Frontend built with Node and served statically or proxied through FastAPI
- `docker-compose.yml` with local storage volume
- Owned by QA

---

## Implementation Plan and File Ownership

| Phase | Work | Owner | Files |
|---|---|---|---|
| 0 | Shared contracts (complete, pending review) | Lead | `backend/app/schemas/**` |
| 1 | Backend skeleton: config, storage, room persistence, FastAPI app, error handlers, asset serving, status/calibration/scene/glb endpoints, pipeline orchestration | Lead | `backend/app/main.py`, `backend/app/config.py`, `backend/app/storage.py`, `backend/app/orchestrator.py`, `backend/app/api/**`, `backend/requirements.txt` |
| 2 | Video ingestion, metadata, FFmpeg/OpenCV frame extraction, blur filtering, deduplication/keyframes | Video agent | `backend/app/services/video_processor.py`, `backend/app/services/frame_selector.py`, `backend/tests/test_video_processor.py` |
| 3 | Feature matching, panorama stitching, candidate wall images | Vision agent | `backend/app/services/visual_reconstruction.py`, `backend/tests/test_visual_reconstruction.py` |
| 4 | Dimension validation/estimation helpers, calibration provenance, rectangular Trimesh mesh, textures/fallback materials, GLB export + reload validation | Geometry agent | `backend/app/services/geometry_estimator.py`, `backend/app/services/calibration.py`, `backend/app/services/scene_generator.py`, `backend/tests/test_geometry.py` |
| 5 | React app: upload, status polling, calibration form in feet, GLB viewer, floor plan, measurement/provenance display, panorama, download | Frontend agent | `frontend/**` |
| 6 | Integration tests, Docker, README, demo/known limitations | QA agent | `integration_tests/**`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `README.md` |

Phases 2 and 4 can run in parallel after phase 1 scaffolding. Vision integrates against
video frames but is developed to the contract. Frontend begins after API contracts are
approved and backend endpoints exist, using real API data and avoiding hardcoded
dimensions.

---

## Verification of Shared Schemas

Validated with Pydantic v2:

- All schema modules compile.
- `CalibrationRequest` and `ReferenceMeasurement` reject `vision_estimated` provenance.
- `RoomDetail` composes `ProcessingState` and calibration correctly.
