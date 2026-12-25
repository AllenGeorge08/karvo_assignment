"""Shared primitives, enums, provenance and error/processing contracts."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

# Internal unit is always meters. The frontend converts to feet for display.
PositiveMeters = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class MeasurementSource(str, Enum):
    """Where a measurement came from. Never relabel one source as another."""

    VISION_ESTIMATED = "vision_estimated"
    USER_MEASURED = "user_measured"
    USER_CORRECTED = "user_corrected"


class DimensionAxis(str, Enum):
    WIDTH = "width"
    LENGTH = "length"
    HEIGHT = "height"


class WallId(str, Enum):
    """Coordinate-based surface IDs using the frozen axis convention.

    X = width, Y = height, Z = length, origin = floor-level room corner.
    """

    FLOOR = "floor"
    CEILING = "ceiling"
    WALL_X_MIN = "wall_x_min"
    WALL_X_MAX = "wall_x_max"
    WALL_Z_MIN = "wall_z_min"
    WALL_Z_MAX = "wall_z_max"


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
    RECONSTRUCTION = "reconstruction"
    ESTIMATION = "estimation"
    CALIBRATION = "calibration"
    SCENE = "scene"


class StageStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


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


class DimensionMeasurement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value_m: PositiveMeters
    source: MeasurementSource
    note: str | None = None


class AssetRef(BaseModel):
    """Reference to a file under the room's local storage directory."""

    model_config = ConfigDict(extra="forbid")

    relative_path: str = Field(
        min_length=1,
        description="Path relative to storage/rooms/{room_id}/, e.g. frames/frame_0001.jpg",
    )
    url: str = Field(
        min_length=1,
        description=(
            "API-relative URL, e.g. /api/rooms/{room_id}/assets/{relative_path} "
            "or /api/rooms/{room_id}/glb"
        ),
    )


class WarningMessage(BaseModel):
    """Non-fatal issue. Presence of warnings must not imply success/failure."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    stage: str | None = None


class ErrorDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: ErrorCode
    message: str = Field(min_length=1)
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    """Uniform API error envelope for all non-2xx responses."""

    model_config = ConfigDict(extra="forbid")

    error: ErrorDetail


class StageState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: StageName
    status: StageStatus
    message: str | None = None
    warnings: list[WarningMessage] = Field(default_factory=list)
    error: ErrorDetail | None = None


class ProcessingState(BaseModel):
    """Status payload returned by GET /api/rooms/{room_id}/status."""

    model_config = ConfigDict(extra="forbid")

    room_id: str = Field(min_length=1)
    status: RoomStatus
    stages: list[StageState] = Field(default_factory=list)
    warnings: list[WarningMessage] = Field(default_factory=list)
    error: ErrorDetail | None = None
    updated_at: datetime
