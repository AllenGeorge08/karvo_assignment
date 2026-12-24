"""Visual reconstruction contracts (output of the vision pipeline)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from .common import AssetRef, WallId, WarningMessage


class PanoramaAsset(BaseModel):
    """Best-effort 2D panorama. Never a metrically accurate 3D reconstruction."""

    model_config = ConfigDict(extra="forbid")

    panorama_id: str = Field(min_length=1)
    image: AssetRef
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_frame_ids: list[str] = Field(min_length=1)


class WallImageCandidate(BaseModel):
    """Candidate wall image. Orientation is None unless genuinely established."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(min_length=1)
    frame_id: str = Field(min_length=1)
    wall: WallId | None = None
    image: AssetRef
    note: str | None = None


class VisualAssets(BaseModel):
    """Returned by the vision agent. Failure must not block geometry setup."""

    model_config = ConfigDict(extra="forbid")

    room_id: str = Field(min_length=1)
    available: bool
    panoramas: list[PanoramaAsset] = Field(default_factory=list)
    wall_candidates: list[WallImageCandidate] = Field(default_factory=list)
    warnings: list[WarningMessage] = Field(default_factory=list)
    error: str | None = None
