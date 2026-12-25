"""Room/API-level contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .common import ProcessingState
from .geometry import CalibrationRequest, RoomScene
from .reconstruction import (
    ReferenceCalibration,
    RoomEstimationResult,
    SparseReconstructionSummary,
)
from .video import VideoMetadata, VideoProcessingResult
from .vision import VisualAssets


class RoomDetail(ProcessingState):
    """Full room record returned by upload and GET /api/rooms/{room_id}."""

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
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
