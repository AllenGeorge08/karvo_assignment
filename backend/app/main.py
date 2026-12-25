"""RoomVision FastAPI application.

Implements the HTTP contract documented in ``architecture.md``:

- POST   /api/rooms
- GET    /api/rooms/{room_id}
- GET    /api/rooms/{room_id}/status
- GET    /api/rooms/{room_id}/assets/{relative_path:path}
- PUT    /api/rooms/{room_id}/reference-calibration
- PUT    /api/rooms/{room_id}/calibration
- POST   /api/rooms/{room_id}/scene
- GET    /api/rooms/{room_id}/scene
- GET    /api/rooms/{room_id}/glb
- GET    /api/health

All non-2xx responses use the shared ``ErrorResponse`` envelope.
"""

from __future__ import annotations

import logging
import mimetypes
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import Settings, get_settings
from app.orchestrator import (
    RoomOrchestrator,
    stage_state,
    sync_room_warnings,
    utcnow,
)
from app.schemas import (
    CalibrationRequest,
    ErrorCode,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ProcessingState,
    ReferenceCalibration,
    RoomDetail,
    RoomEstimationResult,
    RoomScene,
    RoomStatus,
    SparseReconstructionResult,
    StageName,
    StageState,
    StageStatus,
    WarningMessage,
)
from app.services.calibration import validate_calibration
from app.services.geometry_estimator import GeometryError
from app.services.reconstruction_calibration import calibrate_reconstruction_scale
from app.services.room_estimation import estimate_room_dimensions
from app.services.scene_generator import generate_scene
from app.services.video_processor import SUPPORTED_VIDEO_EXTENSIONS
from app.storage import RoomNotFoundError, RoomStore, validate_room_id

logger = logging.getLogger("roomvision.api")

_UPLOAD_CHUNK_BYTES = 1024 * 1024
_ALLOWED_UPLOAD_CONTENT_TYPES = {"application/octet-stream", "binary/octet-stream"}


class ApiError(Exception):
    """Typed API error mapped to the shared ErrorResponse envelope."""

    def __init__(
        self,
        status_code: int,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


def _error_response(status_code: int, detail: ErrorDetail) -> JSONResponse:
    payload = ErrorResponse(error=detail)
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


def _load_room_or_404(store: RoomStore, room_id: str) -> RoomDetail:
    try:
        validate_room_id(room_id)
    except ValueError:
        raise ApiError(404, ErrorCode.ROOM_NOT_FOUND, f"Room not found: {room_id}") from None
    try:
        return store.load_room(room_id)
    except RoomNotFoundError:
        raise ApiError(404, ErrorCode.ROOM_NOT_FOUND, f"Room not found: {room_id}") from None


def _set_stage(
    room: RoomDetail,
    name: StageName,
    status: StageStatus,
    *,
    message: str | None = None,
    warnings: list | None = None,
    error: ErrorDetail | None = None,
) -> None:
    stage: StageState = stage_state(room, name)
    stage.status = status
    stage.message = message
    if warnings is not None:
        stage.warnings = warnings
    stage.error = error


def _safe_filename(filename: str | None) -> str:
    if not filename:
        return "video"
    cleaned = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    cleaned = cleaned.replace("\x00", "")
    return cleaned or "video"


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    store = RoomStore(resolved_settings.storage_dir)
    orchestrator = RoomOrchestrator(store, resolved_settings)

    app = FastAPI(title="RoomVision API", version="0.1.0")
    app.state.settings = resolved_settings
    app.state.store = store
    app.state.orchestrator = orchestrator

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )

    @app.exception_handler(ApiError)
    async def handle_api_error(_request: Any, exc: ApiError) -> JSONResponse:
        return _error_response(
            exc.status_code,
            ErrorDetail(code=exc.code, message=exc.message, details=exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Any, exc: RequestValidationError) -> JSONResponse:
        return _error_response(
            422,
            ErrorDetail(
                code=ErrorCode.VALIDATION_ERROR,
                message="Request validation failed",
                details={"errors": jsonable_encoder(exc.errors())},
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(_request: Any, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            code = ErrorCode.ROOM_NOT_FOUND
        elif exc.status_code in {400, 405, 415, 422}:
            code = ErrorCode.VALIDATION_ERROR
        else:
            code = ErrorCode.INTERNAL_ERROR
        message = exc.detail if isinstance(exc.detail, str) else "HTTP request failed"
        return _error_response(exc.status_code, ErrorDetail(code=code, message=message))

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Any, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error: %s", exc)
        return _error_response(
            500,
            ErrorDetail(
                code=ErrorCode.INTERNAL_ERROR,
                message="Internal server error",
                details={"error_type": type(exc).__name__},
            ),
        )

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post("/api/rooms", response_model=RoomDetail, status_code=201)
    async def create_room(
        background_tasks: BackgroundTasks,
        video: UploadFile = File(...),
    ) -> RoomDetail:
        safe_name = _safe_filename(video.filename)
        extension = Path(safe_name).suffix.lower()
        if extension not in SUPPORTED_VIDEO_EXTENSIONS:
            await video.close()
            raise ApiError(
                415,
                ErrorCode.INVALID_VIDEO_FORMAT,
                f"Unsupported video format: {extension or 'missing extension'}. "
                f"Supported: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}",
                {"filename": safe_name, "extension": extension},
            )
        content_type = (video.content_type or "").lower().split(";")[0].strip()
        if content_type and not content_type.startswith("video/") and content_type not in _ALLOWED_UPLOAD_CONTENT_TYPES:
            await video.close()
            raise ApiError(
                415,
                ErrorCode.INVALID_VIDEO_FORMAT,
                f"Unsupported content type: {content_type}",
                {"content_type": content_type},
            )

        max_bytes = max(1, int(resolved_settings.max_video_size_mb * 1024 * 1024))
        room_id = f"room-{uuid.uuid4().hex[:12]}"
        room_dir = store.create_room_dir(room_id)
        video_path = room_dir / f"video{extension}"
        total_bytes = 0
        try:
            with video_path.open("wb") as destination:
                while True:
                    chunk = await video.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise ApiError(
                            413,
                            ErrorCode.VIDEO_TOO_LARGE,
                            f"Video exceeds the {resolved_settings.max_video_size_mb:g} MB limit",
                            {
                                "max_video_size_mb": resolved_settings.max_video_size_mb,
                                "limit_bytes": max_bytes,
                            },
                        )
                    destination.write(chunk)
            if total_bytes == 0:
                raise ApiError(
                    422,
                    ErrorCode.VIDEO_UNREADABLE,
                    "Uploaded video file is empty",
                    {"filename": safe_name},
                )
        except ApiError:
            store.remove_room_dir(room_id)
            raise
        except OSError as exc:
            store.remove_room_dir(room_id)
            raise ApiError(
                500,
                ErrorCode.INTERNAL_ERROR,
                f"Could not store uploaded video: {exc}",
                {"error_type": type(exc).__name__},
            ) from exc
        finally:
            await video.close()

        now = utcnow()
        room = RoomDetail(
            room_id=room_id,
            status=RoomStatus.PROCESSING_VIDEO,
            stages=[
                StageState(
                    stage=StageName.VIDEO,
                    status=StageStatus.PROCESSING,
                    message="Uploaded video queued for frame extraction",
                ),
                StageState(stage=StageName.VISION, status=StageStatus.PENDING),
                StageState(stage=StageName.RECONSTRUCTION, status=StageStatus.PENDING),
                StageState(stage=StageName.ESTIMATION, status=StageStatus.PENDING),
                StageState(stage=StageName.CALIBRATION, status=StageStatus.PENDING),
                StageState(stage=StageName.SCENE, status=StageStatus.PENDING),
            ],
            warnings=[],
            error=None,
            updated_at=now,
            created_at=now,
        )
        try:
            store.save_room(room)
        except OSError as exc:
            store.remove_room_dir(room_id)
            raise ApiError(
                500,
                ErrorCode.INTERNAL_ERROR,
                f"Could not persist room state: {exc}",
                {"error_type": type(exc).__name__},
            ) from exc

        background_tasks.add_task(orchestrator.process_room, room_id, video_path)
        return room

    @app.get("/api/rooms/{room_id}", response_model=RoomDetail)
    def get_room(room_id: str) -> RoomDetail:
        return _load_room_or_404(store, room_id)

    @app.get("/api/rooms/{room_id}/status", response_model=ProcessingState)
    def get_room_status(room_id: str) -> ProcessingState:
        room = _load_room_or_404(store, room_id)
        return ProcessingState(
            room_id=room.room_id,
            status=room.status,
            stages=room.stages,
            warnings=room.warnings,
            error=room.error,
            updated_at=room.updated_at,
        )

    @app.get("/api/rooms/{room_id}/assets/{relative_path:path}")
    def get_asset(room_id: str, relative_path: str) -> FileResponse:
        try:
            validate_room_id(room_id)
        except ValueError:
            raise ApiError(404, ErrorCode.ASSET_NOT_FOUND, "Asset not found") from None
        if not store.room_dir(room_id).is_dir():
            raise ApiError(404, ErrorCode.ASSET_NOT_FOUND, "Asset not found")
        path = store.resolve_asset_path(room_id, relative_path)
        if path is None:
            raise ApiError(
                404,
                ErrorCode.ASSET_NOT_FOUND,
                f"Asset not found: {relative_path}",
                {"relative_path": relative_path},
            )
        media_type, _ = mimetypes.guess_type(path.name)
        return FileResponse(path, media_type=media_type or "application/octet-stream")

    def _unavailable_estimation(room_id: str, message: str) -> RoomEstimationResult:
        return RoomEstimationResult(
            room_id=room_id,
            available=False,
            warnings=[
                WarningMessage(
                    code="ROOM_ESTIMATION_FAILED",
                    message=message,
                    stage="estimation",
                )
            ],
            error=message,
        )

    @app.put(
        "/api/rooms/{room_id}/reference-calibration", response_model=RoomDetail
    )
    def put_reference_calibration(
        room_id: str, request: ReferenceCalibration
    ) -> RoomDetail:
        """Store a user-supplied reference measurement and rerun estimation.

        The reference is validated by matching its two pixel endpoints to
        reconstructed points in the registered frame. Invalid references are
        rejected and never persisted. When the reference is valid but the
        reconstruction does not support an unambiguous room estimate, the
        response still succeeds with ``room_estimation.available == false``
        and an explicit error; manual dimensions remain required.
        """

        try:
            validate_room_id(room_id)
        except ValueError:
            raise ApiError(404, ErrorCode.ROOM_NOT_FOUND, f"Room not found: {room_id}") from None
        with store.room_lock(room_id):
            room = _load_room_or_404(store, room_id)
            if room.status not in {RoomStatus.AWAITING_CALIBRATION, RoomStatus.READY}:
                raise ApiError(
                    409,
                    ErrorCode.INVALID_STATE,
                    f"Reference calibration cannot be saved while room status is {room.status.value}",
                    {"status": room.status.value},
                )

            room_dir = store.room_dir(room_id)
            reconstruction_path = room_dir / "sparse_reconstruction.json"
            try:
                reconstruction = SparseReconstructionResult.model_validate_json(
                    reconstruction_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                raise ApiError(
                    409,
                    ErrorCode.INVALID_STATE,
                    "Sparse reconstruction is unavailable; reference calibration cannot be applied",
                ) from None
            if not reconstruction.available:
                raise ApiError(
                    409,
                    ErrorCode.INVALID_STATE,
                    "Sparse reconstruction is unavailable; reference calibration cannot be applied",
                    {"error": reconstruction.error},
                )

            try:
                scaled_reconstruction, _record = calibrate_reconstruction_scale(
                    reconstruction, request
                )
            except GeometryError as exc:
                status_code = 409 if exc.code is ErrorCode.INVALID_STATE else 422
                raise ApiError(status_code, exc.code, exc.message, exc.details) from exc

            (room_dir / "sparse_reconstruction_calibrated.json").write_text(
                scaled_reconstruction.model_dump_json(indent=2), encoding="utf-8"
            )

            try:
                estimation = estimate_room_dimensions(
                    room_id, reconstruction, request
                )
            except Exception as exc:
                logger.exception("Unexpected room estimation failure for %s", room_id)
                estimation = _unavailable_estimation(
                    room_id, f"Unexpected room estimation failure: {exc}"
                )

            (room_dir / "room_estimation.json").write_text(
                estimation.model_dump_json(indent=2), encoding="utf-8"
            )

            room.reference_calibration = request.model_copy(deep=True)
            room.room_estimation = estimation
            if room.sparse_reconstruction is not None:
                room.sparse_reconstruction = room.sparse_reconstruction.model_copy(
                    update={"scale_calibrated": True}
                )
            if estimation.available and estimation.dimensions is not None:
                dims = estimation.dimensions
                _set_stage(
                    room,
                    StageName.ESTIMATION,
                    StageStatus.COMPLETED,
                    message=(
                        "Unverified visual estimate: "
                        f"width {dims.width.value_m:.2f} m, "
                        f"length {dims.length.value_m:.2f} m, "
                        f"height {dims.height.value_m:.2f} m"
                    ),
                    warnings=estimation.warnings,
                    error=None,
                )
            else:
                message = estimation.error or "Room estimation unavailable"
                _set_stage(
                    room,
                    StageName.ESTIMATION,
                    StageStatus.FAILED,
                    message=message,
                    warnings=estimation.warnings,
                    error=ErrorDetail(
                        code=ErrorCode.ROOM_ESTIMATION_FAILED, message=message
                    ),
                )
            room.error = None
            room.updated_at = utcnow()
            sync_room_warnings(room)
            store.save_room(room)
            return room

    @app.put("/api/rooms/{room_id}/calibration", response_model=RoomDetail)
    def put_calibration(room_id: str, request: CalibrationRequest) -> RoomDetail:
        try:
            validate_room_id(room_id)
        except ValueError:
            raise ApiError(404, ErrorCode.ROOM_NOT_FOUND, f"Room not found: {room_id}") from None
        with store.room_lock(room_id):
            room = _load_room_or_404(store, room_id)
            if room.status not in {RoomStatus.AWAITING_CALIBRATION, RoomStatus.READY}:
                raise ApiError(
                    409,
                    ErrorCode.INVALID_STATE,
                    f"Calibration cannot be saved while room status is {room.status.value}",
                    {"status": room.status.value},
                )
            try:
                validate_calibration(request)
            except GeometryError as exc:
                status_code = (
                    422
                    if exc.code in {ErrorCode.INVALID_DIMENSIONS, ErrorCode.VALIDATION_ERROR}
                    else 500
                )
                raise ApiError(status_code, exc.code, exc.message, exc.details) from exc

            room.calibration = request.model_copy(deep=True)
            room.scene = None
            store.remove_scene_dir(room_id)
            _set_stage(
                room,
                StageName.CALIBRATION,
                StageStatus.COMPLETED,
                message="User-confirmed dimensions saved in meters",
                warnings=[],
                error=None,
            )
            _set_stage(
                room,
                StageName.SCENE,
                StageStatus.PENDING,
                message="Scene invalidated; ready to generate",
                warnings=[],
                error=None,
            )
            room.status = RoomStatus.AWAITING_CALIBRATION
            room.error = None
            room.updated_at = utcnow()
            sync_room_warnings(room)
            store.save_room(room)
            return room

    @app.post("/api/rooms/{room_id}/scene", response_model=RoomDetail)
    def generate_room_scene(room_id: str) -> RoomDetail:
        try:
            validate_room_id(room_id)
        except ValueError:
            raise ApiError(404, ErrorCode.ROOM_NOT_FOUND, f"Room not found: {room_id}") from None
        with store.room_lock(room_id):
            room = _load_room_or_404(store, room_id)
            if room.status not in {RoomStatus.AWAITING_CALIBRATION, RoomStatus.READY}:
                raise ApiError(
                    409,
                    ErrorCode.INVALID_STATE,
                    f"Scene cannot be generated while room status is {room.status.value}",
                    {"status": room.status.value},
                )
            if room.calibration is None:
                raise ApiError(
                    409,
                    ErrorCode.CALIBRATION_REQUIRED,
                    "User-confirmed room dimensions are required before generating a scene",
                )

            room.status = RoomStatus.GENERATING_SCENE
            room.error = None
            _set_stage(
                room,
                StageName.CALIBRATION,
                StageStatus.COMPLETED,
                message="User-confirmed dimensions saved in meters",
                error=None,
            )
            _set_stage(
                room,
                StageName.SCENE,
                StageStatus.PROCESSING,
                message="Building rectangular room mesh and exporting GLB",
                warnings=[],
                error=None,
            )
            room.updated_at = utcnow()
            sync_room_warnings(room)
            store.save_room(room)

            try:
                scene = generate_scene(
                    room_id,
                    room.calibration,
                    store.room_dir(room_id),
                    visual_assets=room.visual_assets,
                )
            except GeometryError as exc:
                detail = exc.to_error_detail()
                room.status = RoomStatus.FAILED
                room.error = detail
                _set_stage(
                    room,
                    StageName.SCENE,
                    StageStatus.FAILED,
                    message=exc.message,
                    error=detail,
                )
                room.updated_at = utcnow()
                sync_room_warnings(room)
                store.save_room(room)
                status_code = (
                    422
                    if exc.code in {ErrorCode.INVALID_DIMENSIONS, ErrorCode.VALIDATION_ERROR}
                    else 500
                )
                raise ApiError(status_code, exc.code, exc.message, exc.details) from exc
            except Exception as exc:
                detail = ErrorDetail(
                    code=ErrorCode.SCENE_GENERATION_FAILED,
                    message=f"Unexpected scene generation failure: {exc}",
                    details={"error_type": type(exc).__name__},
                )
                room.status = RoomStatus.FAILED
                room.error = detail
                _set_stage(
                    room,
                    StageName.SCENE,
                    StageStatus.FAILED,
                    message=detail.message,
                    error=detail,
                )
                room.updated_at = utcnow()
                sync_room_warnings(room)
                store.save_room(room)
                raise ApiError(500, detail.code, detail.message, detail.details) from exc

            room.scene = scene
            room.status = RoomStatus.READY
            room.error = None
            _set_stage(
                room,
                StageName.SCENE,
                StageStatus.COMPLETED,
                message=f"GLB exported ({scene.glb_size_bytes} bytes)",
                warnings=scene.warnings,
                error=None,
            )
            room.updated_at = utcnow()
            sync_room_warnings(room)
            store.save_room(room)
            return room

    @app.get("/api/rooms/{room_id}/scene", response_model=RoomScene)
    def get_scene(room_id: str) -> RoomScene:
        room = _load_room_or_404(store, room_id)
        if room.status is not RoomStatus.READY or room.scene is None:
            raise ApiError(
                409,
                ErrorCode.INVALID_STATE,
                "Scene is not ready",
                {"status": room.status.value},
            )
        return room.scene

    @app.get("/api/rooms/{room_id}/glb")
    def get_glb(room_id: str) -> FileResponse:
        room = _load_room_or_404(store, room_id)
        if room.scene is None:
            raise ApiError(
                409,
                ErrorCode.INVALID_STATE,
                "No scene is available for this room",
                {"status": room.status.value},
            )
        glb_path = store.room_dir(room_id) / room.scene.glb.relative_path
        try:
            glb_path.resolve().relative_to(store.room_dir(room_id).resolve())
        except (OSError, ValueError):
            raise ApiError(404, ErrorCode.ASSET_NOT_FOUND, "GLB asset not found") from None
        if not glb_path.is_file():
            raise ApiError(404, ErrorCode.ASSET_NOT_FOUND, "GLB asset not found")
        return FileResponse(glb_path, media_type="model/gltf-binary", filename="room.glb")

    return app


app = create_app()
