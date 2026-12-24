import { describe, expect, it } from 'vitest';
import {
  FEET_PER_METER,
  METERS_PER_FOOT,
  feetToMeters,
  formatFeet,
  metersToFeet,
} from '../lib/units';

describe('unit conversion', () => {
  it('uses the exact international foot factor', () => {
    expect(METERS_PER_FOOT).toBe(0.3048);
    expect(feetToMeters(1)).toBe(0.3048);
    expect(feetToMeters(10)).toBe(3.048);
    expect(feetToMeters(20)).toBe(6.096);
    expect(feetToMeters(8)).toBe(2.4384);
  });

  it('round-trips meters and feet', () => {
    expect(metersToFeet(3.048)).toBeCloseTo(10, 10);
    expect(metersToFeet(6.096)).toBeCloseTo(20, 10);
    expect(metersToFeet(feetToMeters(7.25))).toBeCloseTo(7.25, 10);
    expect(FEET_PER_METER).toBeCloseTo(1 / 0.3048, 12);
  });

  it('formats feet for display', () => {
    expect(formatFeet(3.048)).toBe('10.00 ft');
    expect(formatFeet(2.4384, 1)).toBe('8.0 ft');
  });

  it('rejects invalid inputs', () => {
    expect(() => feetToMeters(0)).toThrow();
    expect(() => feetToMeters(-1)).toThrow();
    expect(() => feetToMeters(Number.NaN)).toThrow();
    expect(() => metersToFeet(0)).toThrow();
    expect(() => metersToFeet(Number.POSITIVE_INFINITY)).toThrow();
    expect(() => formatFeet(1, -1)).toThrow();
  });
});
