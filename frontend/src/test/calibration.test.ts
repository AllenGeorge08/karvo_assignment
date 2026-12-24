import { describe, expect, it } from 'vitest';
import {
  buildCalibrationDraft,
  buildReferenceCalibration,
  metersToFeetInput,
  pixelDistancePx,
} from '../lib/calibration';

const frame = { frame_id: 'frame_0001', width: 720, height: 1280 };

describe('ReferenceCalibration builder', () => {
  it('builds the shared contract in meters from feet', () => {
    const result = buildReferenceCalibration({
      frame,
      pointA: { x_px: 100, y_px: 200 },
      pointB: { x_px: 400, y_px: 200 },
      knownFeet: 3,
      source: 'user_measured',
      label: 'Door width',
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.pixelDistancePx).toBe(300);
    expect(result.knownLengthMeters).toBe(0.9144);
    expect(result.calibration).toEqual({
      frame_id: 'frame_0001',
      point_a: { x_px: 100, y_px: 200 },
      point_b: { x_px: 400, y_px: 200 },
      known_length_m: 0.9144,
      source: 'user_measured',
      label: 'Door width',
    });
  });

  it('rejects identical points', () => {
    const result = buildReferenceCalibration({
      frame,
      pointA: { x_px: 10, y_px: 20 },
      pointB: { x_px: 10, y_px: 20 },
      knownFeet: 2,
      source: 'user_measured',
    });
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.errors.join(' ')).toMatch(/distinct/i);
  });

  it('rejects out-of-frame and missing points', () => {
    const missing = buildReferenceCalibration({
      frame,
      pointA: { x_px: 10, y_px: 20 },
      pointB: null,
      knownFeet: 2,
      source: 'user_measured',
    });
    expect(missing.ok).toBe(false);

    const outOfBounds = buildReferenceCalibration({
      frame,
      pointA: { x_px: 10, y_px: 20 },
      pointB: { x_px: 721, y_px: 20 },
      knownFeet: 2,
      source: 'user_measured',
    });
    expect(outOfBounds.ok).toBe(false);
    if (!outOfBounds.ok) expect(outOfBounds.errors.join(' ')).toMatch(/outside/i);
  });

  it('rejects non-positive known length and invalid source', () => {
    const badLength = buildReferenceCalibration({
      frame,
      pointA: { x_px: 0, y_px: 0 },
      pointB: { x_px: 10, y_px: 10 },
      knownFeet: '0',
      source: 'user_measured',
    });
    expect(badLength.ok).toBe(false);

    const badSource = buildReferenceCalibration({
      frame,
      pointA: { x_px: 0, y_px: 0 },
      pointB: { x_px: 10, y_px: 10 },
      knownFeet: '2',
      source: 'vision_estimated' as never,
    });
    expect(badSource.ok).toBe(false);
  });

  it('computes pixel distance', () => {
    expect(pixelDistancePx({ x_px: 0, y_px: 0 }, { x_px: 3, y_px: 4 })).toBe(5);
  });
});

describe('CalibrationRequest draft builder', () => {
  it('converts feet inputs to metres with user provenance', () => {
    const result = buildCalibrationDraft({
      widthFeet: '10',
      lengthFeet: '20',
      heightFeet: '8',
      sources: { width: 'user_measured', length: 'user_measured', height: 'user_measured' },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.request.dimensions.width).toEqual({
      value_m: 3.048,
      source: 'user_measured',
      note: null,
    });
    expect(result.request.dimensions.length.value_m).toBe(6.096);
    expect(result.request.dimensions.height.value_m).toBe(2.4384);
  });

  it('rejects invalid values and vision_estimated provenance', () => {
    const invalid = buildCalibrationDraft({
      widthFeet: '-2',
      lengthFeet: '20',
      heightFeet: '8',
      sources: { width: 'user_measured', length: 'user_measured', height: 'user_measured' },
    });
    expect(invalid.ok).toBe(false);

    const vision = buildCalibrationDraft({
      widthFeet: '10',
      lengthFeet: '20',
      heightFeet: '8',
      sources: { width: 'vision_estimated' as never, length: 'user_measured', height: 'user_measured' },
    });
    expect(vision.ok).toBe(false);
  });

  it('formats metre values for feet inputs', () => {
    expect(metersToFeetInput(3.048)).toBe('10');
    expect(metersToFeetInput(2.4384)).toBe('8');
    expect(metersToFeetInput(1.524)).toBe('5');
  });
});
