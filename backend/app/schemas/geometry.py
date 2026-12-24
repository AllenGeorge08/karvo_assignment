"""Assisted calibration, dimension provenance and 3D scene contracts."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import (
    AssetRef,
    DimensionAxis,
    DimensionMeasurement,
    MeasurementSource,
    PositiveMeters,
    WallId,
    WarningMessage,
)

USER_SOURCES = {MeasurementSource.USER_MEASURED, MeasurementSource.USER_CORRECTED}


class RoomDimensions(BaseModel):
    """Internal dimensions in meters, each with provenance."""

    model_config = ConfigDict(extra="forbid")

    width: DimensionMeasurement
    length: DimensionMeasurement
    height: DimensionMeasurement


class ReferenceMeasurement(BaseModel):
    """Optional single user-supplied reference measurement.

    It is recorded for calibration context and never extrapolated into all
    room dimensions automatically.
    """

    model_config = ConfigDict(extra="forbid")

    axis: DimensionAxis
    value_m: PositiveMeters
    source: MeasurementSource
    label: str | None = None

    @model_validator(mode="after")
    def user_provided_only(self) -> "ReferenceMeasurement":
        if self.source not in USER_SOURCES:
            raise ValueError(
                "reference measurement must be user_measured or user_corrected"
            )
        return self


class CalibrationRequest(BaseModel):
    """User-confirmed room dimensions. All three axes are required explicitly."""

    model_config = ConfigDict(extra="forbid")

    dimensions: RoomDimensions
    reference_measurement: ReferenceMeasurement | None = None

    @model_validator(mode="after")
    def confirmed_dimensions_only(self) -> "CalibrationRequest":
        for axis, measurement in (
            ("width", self.dimensions.width),
            ("length", self.dimensions.length),
            ("height", self.dimensions.height),
        ):
            if measurement.source not in USER_SOURCES:
                raise ValueError(
                    f"{axis} must be user_measured or user_corrected"
                )
        return self


class RoomScene(BaseModel):
    """Generated rectangular room scene and exported GLB."""

    model_config = ConfigDict(extra="forbid")

    room_id: str = Field(min_length=1)
    dimensions: RoomDimensions
    reference_measurement: ReferenceMeasurement | None = None
    wall_textures: dict[WallId, AssetRef] = Field(default_factory=dict)
    glb: AssetRef
    glb_size_bytes: int = Field(ge=1)
    generated_at: datetime
    warnings: list[WarningMessage] = Field(default_factory=list)
