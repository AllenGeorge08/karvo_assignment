import type { RoomDimensions } from '../api/types';
import type { DimensionDraftPreview } from './calibration';

/**
 * Actual world-space room bounds measured from the loaded GLB (Three.js axes:
 * X = width, Y = height, Z = length). Metres.
 */
export interface SceneBounds {
  widthM: number;
  heightM: number;
  lengthM: number;
}

export function equalWithinTolerance(a: number, b: number, tolerance = 0.01): boolean {
  return Math.abs(a - b) <= tolerance;
}

export function boundsMatchSceneDimensions(bounds: SceneBounds, dimensions: RoomDimensions): boolean {
  return (
    equalWithinTolerance(bounds.widthM, dimensions.width.value_m) &&
    equalWithinTolerance(bounds.heightM, dimensions.height.value_m) &&
    equalWithinTolerance(bounds.lengthM, dimensions.length.value_m)
  );
}

/**
 * Overlay valid calibration-draft dimensions onto the bounds measured from the
 * actual GLB. This produces preview bounds for the viewer/diagrams without
 * changing the GLB file or its stored metadata.
 */
export function resolveDisplayBounds(
  measured: SceneBounds,
  draftPreview: DimensionDraftPreview | null,
): { bounds: SceneBounds; isDraft: boolean } {
  if (!draftPreview) return { bounds: measured, isDraft: false };
  const positive = (value: number | undefined, fallback: number): number =>
    value !== undefined && Number.isFinite(value) && value > 0 ? value : fallback;
  const widthM = positive(draftPreview.valuesMeters.width, measured.widthM);
  const heightM = positive(draftPreview.valuesMeters.height, measured.heightM);
  const lengthM = positive(draftPreview.valuesMeters.length, measured.lengthM);
  const isDraft =
    widthM !== measured.widthM || heightM !== measured.heightM || lengthM !== measured.lengthM;
  return { bounds: { widthM, heightM, lengthM }, isDraft };
}

/** Per-axis scale factors to visually preview draft bounds on the loaded GLB. */
export function computePreviewScale(
  measured: SceneBounds,
  display: SceneBounds,
): [number, number, number] {
  return [
    display.widthM / measured.widthM,
    display.heightM / measured.heightM,
    display.lengthM / measured.lengthM,
  ];
}

export const SURFACE_LABELS: Record<string, string> = {
  floor: 'Floor',
  ceiling: 'Ceiling',
  wall_x_min: 'Wall X min',
  wall_x_max: 'Wall X max',
  wall_z_min: 'Wall Z min',
  wall_z_max: 'Wall Z max',
};
