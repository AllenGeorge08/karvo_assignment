"""Exact unit conversion helpers.

Backend/API/internal geometry always uses meters. Feet are for CLI/UI display
and user input only.
"""

from __future__ import annotations

import math

METERS_PER_FOOT = 0.3048
FEET_PER_METER = 1.0 / METERS_PER_FOOT


def _finite_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def feet_to_meters(feet: float) -> float:
    """Convert feet to meters. Raises ValueError for non-positive/invalid input."""

    value = _finite_number(feet, "feet")
    if value <= 0:
        raise ValueError("feet must be positive")
    return value * METERS_PER_FOOT


def meters_to_feet(meters: float) -> float:
    """Convert meters to feet. Raises ValueError for non-positive/invalid input."""

    value = _finite_number(meters, "meters")
    if value <= 0:
        raise ValueError("meters must be positive")
    return value * FEET_PER_METER


def format_feet(meters: float, *, decimals: int = 2) -> str:
    """Format a meter value as feet for human-facing display."""

    if isinstance(decimals, bool) or not isinstance(decimals, int) or decimals < 0:
        raise ValueError("decimals must be a non-negative integer")
    return f"{meters_to_feet(meters):.{decimals}f} ft"
