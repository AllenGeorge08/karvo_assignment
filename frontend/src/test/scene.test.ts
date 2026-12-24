import { describe, expect, it } from 'vitest';
import { computePreviewScale, resolveDisplayBounds } from '../lib/scene';

const measured = { widthM: 3, heightM: 2.5, lengthM: 4 };

describe('draft display bounds', () => {
  it('keeps measured GLB bounds when no draft preview exists', () => {
    const result = resolveDisplayBounds(measured, null);
    expect(result.isDraft).toBe(false);
    expect(result.bounds).toEqual(measured);
  });

  it('overlays valid draft axes and keeps untouched axes from the GLB', () => {
    const result = resolveDisplayBounds(measured, {
      valuesMeters: { width: 3.6576, height: 2.7432 },
      sources: { width: 'user_corrected', height: 'user_measured' },
    });
    expect(result.isDraft).toBe(true);
    expect(result.bounds.widthM).toBeCloseTo(3.6576, 6);
    expect(result.bounds.heightM).toBeCloseTo(2.7432, 6);
    expect(result.bounds.lengthM).toBe(4);
  });

  it('does not mark identical draft values as a modified preview', () => {
    const result = resolveDisplayBounds(measured, {
      valuesMeters: { width: 3, height: 2.5, length: 4 },
      sources: { width: 'user_measured', height: 'user_measured', length: 'user_measured' },
    });
    expect(result.isDraft).toBe(false);
  });

  it('computes per-axis visual preview scale factors', () => {
    expect(computePreviewScale(measured, { widthM: 6, heightM: 5, lengthM: 2 })).toEqual([
      2,
      2,
      0.5,
    ]);
  });
});
