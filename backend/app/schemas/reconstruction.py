"""Assisted reconstruction, reference calibration and room estimation contracts."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .common import MeasurementSource, PositiveMeters, WarningMessage

NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]


def _check_finite_tuple(value: tuple[float, ...], length: int, name: str) -> None:
    if len(value) != length or any(
        isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item))
        for item in value
    ):
        raise ValueError(f"{name} must contain {length} finite numbers")


class PixelPoint(BaseModel):
    """A pixel coordinate (origin top-left) in a specific extracted frame."""

    model_config = ConfigDict(extra="forbid")

    x_px: NonNegativeFloat
    y_px: NonNegativeFloat


class ReferenceCalibration(BaseModel):
    """User-supplied known distance between two pixels in one frame.

    Backend/API values are always meters. A UI/CLI entering feet converts to
    meters before constructing this model.
    """

    model_config = ConfigDict(extra="forbid")

    frame_id: str = Field(min_length=1)
    point_a: PixelPoint
    point_b: PixelPoint
    known_length_m: PositiveMeters
    source: MeasurementSource
    label: str | None = None

    @model_validator(mode="after")
    def validate_reference(self) -> "ReferenceCalibration":
        if self.source not in {
            MeasurementSource.USER_MEASURED,
            MeasurementSource.USER_CORRECTED,
        }:
            raise ValueError("reference source must be user_measured or user_corrected")
        if self.point_a == self.point_b:
            raise ValueError("reference point_a and point_b must be distinct")
        return self


class CameraIntrinsics(BaseModel):
    """Approximate pinhole camera intrinsics and the documented assumption."""

    model_config = ConfigDict(extra="forbid")

    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    fx_px: float = Field(gt=0, allow_inf_nan=False)
    fy_px: float = Field(gt=0, allow_inf_nan=False)
    cx_px: float = Field(ge=0, allow_inf_nan=False)
    cy_px: float = Field(ge=0, allow_inf_nan=False)
    assumed_horizontal_fov_deg: float = Field(gt=0, lt=180, allow_inf_nan=False)
    note: str | None = None


class CameraPose(BaseModel):
    """Camera pose in the reconstruction's arbitrary coordinate frame."""

    model_config = ConfigDict(extra="forbid")

    frame_id: str = Field(min_length=1)
    rotation: list[list[float]] = Field(min_length=3, max_length=3)
    translation: tuple[float, float, float]
    inlier_count: int | None = Field(default=None, ge=0)

    @field_validator("rotation")
    @classmethod
    def validate_rotation_shape(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) != 3 or any(len(row) != 3 for row in value):
            raise ValueError("rotation must be a 3x3 matrix")
        for row in value:
            _check_finite_tuple(tuple(row), 3, "rotation row")
        return value

    @field_validator("translation")
    @classmethod
    def validate_translation(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        _check_finite_tuple(tuple(value), 3, "translation")
        return value


class ReconstructionPoint(BaseModel):
    """A sparse 3D point in reconstruction units.

    Units are arbitrary until reference scale calibration is applied.
    """

    model_config = ConfigDict(extra="forbid")

    point_id: str = Field(min_length=1)
    xyz: tuple[float, float, float]

    @field_validator("xyz")
    @classmethod
    def validate_xyz(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        _check_finite_tuple(tuple(value), 3, "xyz")
        return value


class PointObservation(BaseModel):
    """Projection of a reconstructed point into a registered frame."""

    model_config = ConfigDict(extra="forbid")

    frame_id: str = Field(min_length=1)
    point_id: str = Field(min_length=1)
    x_px: NonNegativeFloat
    y_px: NonNegativeFloat
    reprojection_error_px: NonNegativeFloat | None = None


class SparseReconstructionMetrics(BaseModel):
    """Measured reconstruction quality metrics (not invented confidence)."""

    model_config = ConfigDict(extra="forbid")

    registered_frames: int = Field(ge=0)
    point_count: int = Field(ge=0)
    observation_count: int = Field(ge=0)
    mean_reprojection_error_px: NonNegativeFloat | None = None
    median_reprojection_error_px: NonNegativeFloat | None = None


class SparseReconstructionResult(BaseModel):
    """Output of CPU-only sparse SfM.

    The reconstruction is unscaled unless `scale_calibrated` is true after a
    reference measurement has been applied.
    """

    model_config = ConfigDict(extra="forbid")

    room_id: str = Field(min_length=1)
    available: bool
    intrinsics: CameraIntrinsics | None = None
    registered_frame_ids: list[str] = Field(default_factory=list)
    cameras: list[CameraPose] = Field(default_factory=list)
    points: list[ReconstructionPoint] = Field(default_factory=list)
    observations: list[PointObservation] = Field(default_factory=list)
    metrics: SparseReconstructionMetrics
    scale_calibrated: bool = False
    warnings: list[WarningMessage] = Field(default_factory=list)
    error: str | None = None


class SparseReconstructionSummary(BaseModel):
    """Compact SfM status for RoomDetail.

    The full point cloud, cameras and observations are persisted alongside room
    storage and are not repeated in every room-state response.
    """

    model_config = ConfigDict(extra="forbid")

    room_id: str = Field(min_length=1)
    available: bool
    registered_frame_ids: list[str] = Field(default_factory=list)
    metrics: SparseReconstructionMetrics
    scale_calibrated: bool = False
    warnings: list[WarningMessage] = Field(default_factory=list)
    error: str | None = None

    @classmethod
    def from_result(cls, result: SparseReconstructionResult) -> "SparseReconstructionSummary":
        if not isinstance(result, SparseReconstructionResult):
            raise TypeError("result must be a SparseReconstructionResult")
        return cls(
            room_id=result.room_id,
            available=result.available,
            registered_frame_ids=list(result.registered_frame_ids),
            metrics=result.metrics.model_copy(deep=True),
            scale_calibrated=result.scale_calibrated,
            warnings=[
                warning.model_copy(deep=True) for warning in result.warnings
            ],
            error=result.error,
        )


class ScaleCalibrationRecord(BaseModel):
    """Record of how a reference measurement scaled a reconstruction."""

    model_config = ConfigDict(extra="forbid")

    reference: ReferenceCalibration
    scale_factor: PositiveMeters
    unscaled_distance: PositiveMeters
    matched_point_ids: tuple[str, str]
    endpoint_match_errors_px: tuple[NonNegativeFloat, NonNegativeFloat]


class PlaneEstimate(BaseModel):
    """A plane fitted to scaled reconstruction points."""

    model_config = ConfigDict(extra="forbid")

    normal: tuple[float, float, float]
    offset: float
    inlier_count: int = Field(gt=0)
    rms_residual_m: NonNegativeFloat
    role: str | None = None

    @field_validator("normal")
    @classmethod
    def validate_normal(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        _check_finite_tuple(tuple(value), 3, "normal")
        if not math.isfinite(float(value[0])):
            raise ValueError("normal must be finite")
        return value

    @field_validator("offset")
    @classmethod
    def validate_offset(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("offset must be finite")
        return value


class DimensionEstimate(BaseModel):
    """A visual estimate that is explicitly unverified and has uncertainty."""

    model_config = ConfigDict(extra="forbid")

    value_m: PositiveMeters
    source: Literal[MeasurementSource.VISION_ESTIMATED] = MeasurementSource.VISION_ESTIMATED
    uncertainty_m: NonNegativeFloat
    verified: Literal[False] = False
    note: str | None = None


class EstimatedRoomDimensions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    width: DimensionEstimate
    length: DimensionEstimate
    height: DimensionEstimate


class RoomEstimationResult(BaseModel):
    """Assisted room estimate from scaled sparse reconstruction.

    `available=False` means no reliable dimension estimate was produced;
    callers must fall back to manual user measurements.
    """

    model_config = ConfigDict(extra="forbid")

    room_id: str = Field(min_length=1)
    available: bool
    dimensions: EstimatedRoomDimensions | None = None
    scale_calibration: ScaleCalibrationRecord | None = None
    planes: list[PlaneEstimate] = Field(default_factory=list)
    points_total: int = Field(default=0, ge=0)
    points_used: int = Field(default=0, ge=0)
    warnings: list[WarningMessage] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def validate_available_dimensions(self) -> "RoomEstimationResult":
        if self.available and self.dimensions is None:
            raise ValueError("available room estimate must include dimensions")
        if self.available and self.error is not None:
            raise ValueError("available room estimate must not include an error")
        if not self.available and self.dimensions is not None:
            raise ValueError("unavailable room estimate must not include dimensions")
        return self
