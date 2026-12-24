"""Video processing contracts (output of the video pipeline)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from .common import AssetRef, WarningMessage


class VideoMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1)
    content_type: str | None = None
    size_bytes: int = Field(ge=1)
    duration_s: float = Field(gt=0, allow_inf_nan=False)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0, allow_inf_nan=False)
    codec: str | None = None


class ExtractedFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_id: str = Field(min_length=1)
    timestamp_s: float = Field(ge=0, allow_inf_nan=False)
    image: AssetRef
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    blur_score: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Laplacian variance; higher means sharper.",
    )


class VideoProcessingResult(BaseModel):
    """Returned by the video agent's service and stored on the room."""

    model_config = ConfigDict(extra="forbid")

    room_id: str = Field(min_length=1)
    video: VideoMetadata
    extracted_frames: list[ExtractedFrame] = Field(default_factory=list)
    selected_frames: list[ExtractedFrame] = Field(default_factory=list)
    warnings: list[WarningMessage] = Field(default_factory=list)
