"""Assisted calibration validation for RoomVision.

Consumes the shared ``CalibrationRequest`` contract without redefining it.
Dimensions and provenance are preserved exactly. A reference measurement is
kept as calibration context only and is never extrapolated to other axes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.schemas import (
    CalibrationRequest,
    DimensionAxis,
    DimensionMeasurement,
    ErrorCode,
    MeasurementSource,
    ReferenceMeasurement,
    RoomDimensions,
)

from .geometry_estimator import (
    GeometryError,
    validate_dimension_value,
)

__all__ = [
    "GeometryError",
    "ValidatedCalibration",
    "validate_calibration",
]

_USER_SOURCES = {
    MeasurementSource.USER_MEASURED,
    MeasurementSource.USER_CORRECTED,
}


@dataclass(frozen=True)
class ValidatedCalibration:
    """Validated, immutable view of a user-confirmed calibration request.

    Holds the original shared-contract models so provenance, notes and the
    optional reference remain untouched.
    """

    dimensions: RoomDimensions
    reference_measurement: ReferenceMeasurement | None

    @property
    def width_m(self) -> float:
        return float(self.dimensions.width.value_m)

    @property
    def length_m(self) -> float:
        return float(self.dimensions.length.value_m)

    @property
    def height_m(self) -> float:
        return float(self.dimensions.height.value_m)

    @property
    def measurements(self) -> tuple[tuple[DimensionAxis, DimensionMeasurement], ...]:
        return (
            (DimensionAxis.WIDTH, self.dimensions.width),
            (DimensionAxis.LENGTH, self.dimensions.length),
            (DimensionAxis.HEIGHT, self.dimensions.height),
        )


def _validate_measurement(
    axis: DimensionAxis,
    measurement: Any,
    *,
    require_user_source: bool,
) -> None:
    if not isinstance(measurement, DimensionMeasurement):
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            f"{axis.value} dimension is missing or malformed",
            {"axis": axis.value},
        )
    if require_user_source and measurement.source not in _USER_SOURCES:
        raise GeometryError(
            ErrorCode.INVALID_DIMENSIONS,
            f"{axis.value} must be user_measured or user_corrected",
            {
                "axis": axis.value,
                "source": getattr(measurement.source, "value", str(measurement.source)),
            },
        )
    validate_dimension_value(measurement.value_m, axis=axis)


def validate_calibration(request: Any) -> ValidatedCalibration:
    """Validate a ``CalibrationRequest`` and return a ``ValidatedCalibration``.

    Pydantic already enforces most rules on construction, but this function
    re-checks explicitly so objects created via ``model_construct`` or loaded
    from untrusted persistence cannot bypass validation. It never modifies,
    extrapolates or relabels any measurement.
    """

    if not isinstance(request, CalibrationRequest):
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            "calibration must be a CalibrationRequest",
            {"type": type(request).__name__},
        )
    if not isinstance(request.dimensions, RoomDimensions):
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            "calibration dimensions are missing or malformed",
        )

    for axis, measurement in (
        (DimensionAxis.WIDTH, request.dimensions.width),
        (DimensionAxis.LENGTH, request.dimensions.length),
        (DimensionAxis.HEIGHT, request.dimensions.height),
    ):
        _validate_measurement(axis, measurement, require_user_source=True)

    reference = request.reference_measurement
    if reference is not None:
        if not isinstance(reference, ReferenceMeasurement):
            raise GeometryError(
                ErrorCode.VALIDATION_ERROR,
                "reference_measurement is malformed",
            )
        if reference.source not in _USER_SOURCES:
            raise GeometryError(
                ErrorCode.INVALID_DIMENSIONS,
                "reference measurement must be user_measured or user_corrected",
                {
                    "source": getattr(reference.source, "value", str(reference.source)),
                },
            )
        if not isinstance(reference.axis, DimensionAxis):
            raise GeometryError(
                ErrorCode.VALIDATION_ERROR,
                "reference measurement axis is invalid",
            )
        validate_dimension_value(reference.value_m, axis=reference.axis)

    # Copy the validated models. The reference is stored verbatim and never
    # applied to any dimension axis.
    dimensions = request.dimensions.model_copy(deep=True)
    reference_copy = (
        reference.model_copy(deep=True) if reference is not None else None
    )
    return ValidatedCalibration(
        dimensions=dimensions,
        reference_measurement=reference_copy,
    )
