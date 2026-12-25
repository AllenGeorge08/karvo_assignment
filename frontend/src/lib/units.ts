/**
 * Exact unit conversion helpers. Internal/API units are meters; feet are used
 * only for UI display and input. 1 international foot = 0.3048 m exactly.
 */

export const METERS_PER_FOOT = 0.3048;
export const FEET_PER_METER = 1 / METERS_PER_FOOT;

function finiteNumber(value: number, name: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error(`${name} must be a finite number`);
  }
  return value;
}

export function feetToMeters(feet: number): number {
  const value = finiteNumber(feet, 'feet');
  if (value <= 0) throw new Error('feet must be positive');
  // Trim binary floating-point noise (e.g. 3 * 0.3048) without changing the
  // exact 0.3048 factor. 12 significant digits is far beyond mm precision.
  return Number((value * METERS_PER_FOOT).toPrecision(12));
}

export function metersToFeet(meters: number): number {
  const value = finiteNumber(meters, 'meters');
  if (value <= 0) throw new Error('meters must be positive');
  return Number((value * FEET_PER_METER).toPrecision(12));
}

export function formatFeet(meters: number, decimals = 2): string {
  if (!Number.isInteger(decimals) || decimals < 0) {
    throw new Error('decimals must be a non-negative integer');
  }
  return `${metersToFeet(meters).toFixed(decimals)} ft`;
}

export function formatFeetValue(feet: number, decimals = 2): string {
  return `${finiteNumber(feet, 'feet').toFixed(decimals)} ft`;
}

export function formatFeetNonNegative(meters: number, decimals = 2): string {
  const value = finiteNumber(meters, 'meters');
  if (value < 0) throw new Error('meters must be non-negative');
  if (!Number.isInteger(decimals) || decimals < 0) {
    throw new Error('decimals must be a non-negative integer');
  }
  return `${(value * FEET_PER_METER).toFixed(decimals)} ft`;
}

export function formatMeters(meters: number, decimals = 3): string {
  return `${finiteNumber(meters, 'meters').toFixed(decimals)} m`;
}
