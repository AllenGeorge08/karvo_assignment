"""Shared RoomVision Pydantic contracts.

All agents must import these models. Do not redefine or edit them without
lead approval.
"""

from .common import (
    AssetRef,
    DimensionAxis,
    DimensionMeasurement,
    ErrorCode,
    ErrorDetail,
    ErrorResponse,
    MeasurementSource,
    ProcessingState,
    RoomStatus,
    StageName,
    StageState,
    StageStatus,
    WallId,
    WarningMessage,
)
from .geometry import (
    CalibrationRequest,
    ReferenceMeasurement,
    RoomDimensions,
    RoomScene,
)
from .room import HealthResponse, RoomDetail
from .reconstruction import (
    CameraIntrinsics,
    CameraPose,
    DimensionEstimate,
    EstimatedRoomDimensions,
    PixelPoint,
    PlaneEstimate,
    PointObservation,
    ReconstructionPoint,
    ReferenceCalibration,
    RoomEstimationResult,
    ScaleCalibrationRecord,
    SparseReconstructionMetrics,
    SparseReconstructionResult,
    SparseReconstructionSummary,
)
from .video import ExtractedFrame, VideoMetadata, VideoProcessingResult
from .vision import PanoramaAsset, VisualAssets, WallImageCandidate

__all__ = [
    "AssetRef",
    "CalibrationRequest",
    "CameraIntrinsics",
    "CameraPose",
    "DimensionAxis",
    "DimensionEstimate",
    "DimensionMeasurement",
    "ErrorCode",
    "ErrorDetail",
    "ErrorResponse",
    "EstimatedRoomDimensions",
    "ExtractedFrame",
    "HealthResponse",
    "MeasurementSource",
    "PanoramaAsset",
    "PixelPoint",
    "PlaneEstimate",
    "PointObservation",
    "ProcessingState",
    "ReconstructionPoint",
    "ReferenceCalibration",
    "ReferenceMeasurement",
    "RoomDetail",
    "RoomDimensions",
    "RoomEstimationResult",
    "RoomScene",
    "RoomStatus",
    "ScaleCalibrationRecord",
    "SparseReconstructionMetrics",
    "SparseReconstructionResult",
    "SparseReconstructionSummary",
    "StageName",
    "StageState",
    "StageStatus",
    "VideoMetadata",
    "VideoProcessingResult",
    "VisualAssets",
    "WallId",
    "WallImageCandidate",
    "WarningMessage",
]
