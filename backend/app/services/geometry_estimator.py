"""Room dimension validation and coordinate helpers for RoomVision.

This module deliberately does not estimate room dimensions from video or image
data. RoomVision only supports user-confirmed, rectangular rooms, so the
geometry service's job is validation and exact coordinate derivation rather
than speculative inference.

Coordinate convention (frozen):
    X = width, Y = height, Z = length, origin = floor-level room corner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from app.schemas import DimensionAxis, ErrorCode, ErrorDetail

__all__ = [
    "ROOM_MAX_DIMENSION_M",
    "ROOM_MIN_DIMENSION_M",
    "GeometryError",
    "RoomBounds",
    "compute_room_bounds",
    "validate_dimension_value",
    "validate_room_dimension_values",
]

# Practical bounds for a walkthrough-scanned indoor room. They reject obvious
# typos (millimetres entered as metres, century-scale values) without encoding
# an arbitrary aspect-ratio rule that could reject valid rooms.
ROOM_MIN_DIMENSION_M = 0.1
ROOM_MAX_DIMENSION_M = 100.0


class GeometryError(Exception):
    """Typed fatal error carrying a shared :class:`ErrorCode`.

    The API/orchestrator layer maps this to ``ErrorDetail``/``ErrorResponse``;
    no shared response contract is redefined here.
    """

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    def to_error_detail(self) -> ErrorDetail:
        return ErrorDetail(code=self.code, message=self.message, details=self.details)


@dataclass(frozen=True)
class RoomBounds:
    """Axis-aligned bounds in meters. Coordinates are (x, y, z)."""

    min_corner: tuple[float, float, float]
    max_corner: tuple[float, float, float]

    @property
    def size(self) -> tuple[float, float, float]:
        return (
            self.max_corner[0] - self.min_corner[0],
            self.max_corner[1] - self.min_corner[1],
            self.max_corner[2] - self.min_corner[2],
        )


def validate_dimension_value(
    value_m: Any,
    *,
    axis: DimensionAxis | str,
    min_m: float = ROOM_MIN_DIMENSION_M,
    max_m: float = ROOM_MAX_DIMENSION_M,
) -> float:
    """Validate one room dimension in meters and return it as a float.

    Rejects booleans, non-numbers, NaN/infinity and out-of-range values with a
    ``GeometryError(INVALID_DIMENSIONS)``.
    """

    axis_name = axis.value if isinstance(axis, DimensionAxis) else str(axis)
    if isinstance(value_m, bool) or not isinstance(value_m, (int, float)):
        raise GeometryError(
            ErrorCode.INVALID_DIMENSIONS,
            f"{axis_name} must be a finite number in meters",
            {"axis": axis_name, "value": repr(value_m)},
        )
    value = float(value_m)
    if not math.isfinite(value):
        raise GeometryError(
            ErrorCode.INVALID_DIMENSIONS,
            f"{axis_name} must be a finite number in meters",
            {"axis": axis_name, "value": repr(value_m)},
        )
    if value < min_m or value > max_m:
        raise GeometryError(
            ErrorCode.INVALID_DIMENSIONS,
            f"{axis_name} must be between {min_m} m and {max_m} m",
            {"axis": axis_name, "value_m": value, "min_m": min_m, "max_m": max_m},
        )
    return value


def validate_room_dimension_values(
    width_m: Any,
    length_m: Any,
    height_m: Any,
) -> tuple[float, float, float]:
    """Validate the three room dimensions and return ``(width, length, height)``."""

    return (
        validate_dimension_value(width_m, axis=DimensionAxis.WIDTH),
        validate_dimension_value(length_m, axis=DimensionAxis.LENGTH),
        validate_dimension_value(height_m, axis=DimensionAxis.HEIGHT),
    )


def compute_room_bounds(width_m: Any, length_m: Any, height_m: Any) -> RoomBounds:
    """Return the exact bounds of a rectangular room anchored at the origin.

    X spans width, Y spans height, Z spans length.
    """

    width, length, height = validate_room_dimension_values(
        width_m, length_m, height_m
    )
    return RoomBounds(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(width, height, length),
    )
