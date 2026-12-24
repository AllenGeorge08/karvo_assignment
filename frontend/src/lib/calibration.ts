import type {
  CalibrationRequest,
  DimensionAxis,
  DimensionMeasurement,
  ExtractedFrame,
  PixelPoint,
  ReferenceCalibration,
  RoomDimensions,
  UserMeasurementSource,
} from '../api/types';
import { feetToMeters, metersToFeet } from './units';

export interface ReferenceValidationOk {
  ok: true;
  calibration: ReferenceCalibration;
  pixelDistancePx: number;
  knownLengthMeters: number;
}

export interface ValidationFail {
  ok: false;
  errors: string[];
}

export type ReferenceValidationResult = ReferenceValidationOk | ValidationFail;

export interface ReferenceDraftInput {
  frame: Pick<ExtractedFrame, 'frame_id' | 'width' | 'height'> | null;
  pointA: PixelPoint | null;
  pointB: PixelPoint | null;
  knownFeet: number | string;
  source: UserMeasurementSource;
  label?: string | null;
}

export function pixelDistancePx(a: PixelPoint, b: PixelPoint): number {
  return Math.hypot(a.x_px - b.x_px, a.y_px - b.y_px);
}

function validPoint(point: PixelPoint | null, frame: Pick<ExtractedFrame, 'width' | 'height'>, label: string): string | null {
  if (!point) return `${label} point has not been selected`;
  if (!Number.isFinite(point.x_px) || !Number.isFinite(point.y_px)) {
    return `${label} point has non-finite coordinates`;
  }
  if (point.x_px < 0 || point.x_px > frame.width || point.y_px < 0 || point.y_px > frame.height) {
    return `${label} point is outside the ${frame.width}×${frame.height} frame`;
  }
  return null;
}

/**
 * Validate two-point frame selection and build the shared ReferenceCalibration
 * payload. UI enters feet; the payload stores meters (1 ft = 0.3048 m exactly).
 */
export function buildReferenceCalibration(input: ReferenceDraftInput): ReferenceValidationResult {
  const errors: string[] = [];
  if (!input.frame) {
    errors.push('Select a frame before choosing reference points');
  }
  if (input.source !== 'user_measured' && input.source !== 'user_corrected') {
    errors.push('Reference source must be user_measured or user_corrected');
  }

  const knownFeet =
    typeof input.knownFeet === 'string'
      ? input.knownFeet.trim() === ''
        ? Number.NaN
        : Number(input.knownFeet)
      : input.knownFeet;
  if (!Number.isFinite(knownFeet) || knownFeet <= 0) {
    errors.push('Known distance must be a positive number of feet');
  }

  let knownLengthMeters = Number.NaN;
  if (Number.isFinite(knownFeet) && knownFeet > 0) {
    knownLengthMeters = feetToMeters(knownFeet);
  }

  if (input.frame) {
    const aError = validPoint(input.pointA, input.frame, 'A');
    const bError = validPoint(input.pointB, input.frame, 'B');
    if (aError) errors.push(aError);
    if (bError) errors.push(bError);
  }

  let distance = 0;
  if (input.pointA && input.pointB) {
    distance = pixelDistancePx(input.pointA, input.pointB);
    if (distance <= 1e-6) {
      errors.push('Point A and point B must be distinct');
    }
  }

  if (errors.length > 0 || !input.frame || !input.pointA || !input.pointB) {
    return { ok: false, errors };
  }

  return {
    ok: true,
    pixelDistancePx: distance,
    knownLengthMeters,
    calibration: {
      frame_id: input.frame.frame_id,
      point_a: { x_px: input.pointA.x_px, y_px: input.pointA.y_px },
      point_b: { x_px: input.pointB.x_px, y_px: input.pointB.y_px },
      known_length_m: knownLengthMeters,
      source: input.source,
      label: input.label ?? null,
    },
  };
}

export const DIMENSION_AXES: ReadonlyArray<{
  key: DimensionAxis;
  short: string;
  label: string;
  description: string;
}> = [
  { key: 'width', short: 'W', label: 'Width (X)', description: 'X axis' },
  { key: 'length', short: 'L', label: 'Length (Z)', description: 'Z axis' },
  { key: 'height', short: 'H', label: 'Height (Y)', description: 'Y axis' },
];

export type DimensionDraftFeet = Record<DimensionAxis, string>;
export type DimensionDraftSources = Record<DimensionAxis, UserMeasurementSource>;

export interface CalibrationDraftInput {
  widthFeet: string;
  lengthFeet: string;
  heightFeet: string;
  sources: DimensionDraftSources;
  notes?: Partial<Record<DimensionAxis, string | null>>;
}

export interface CalibrationDraftOk {
  ok: true;
  request: CalibrationRequest;
  valuesMeters: Record<DimensionAxis, number>;
}

export type CalibrationDraftResult = CalibrationDraftOk | ValidationFail;

/** Build a CalibrationRequest draft from feet inputs. Never fabricates a vision estimate. */
export function buildCalibrationDraft(input: CalibrationDraftInput): CalibrationDraftResult {
  const errors: string[] = [];
  const raw: Record<DimensionAxis, string> = {
    width: input.widthFeet,
    length: input.lengthFeet,
    height: input.heightFeet,
  };
  const meters = {} as Record<DimensionAxis, number>;
  const measurements = {} as Record<DimensionAxis, DimensionMeasurement>;

  for (const axis of ['width', 'length', 'height'] as const) {
    const trimmed = raw[axis].trim();
    const value = trimmed === '' ? Number.NaN : Number(trimmed);
    if (!Number.isFinite(value) || value <= 0) {
      errors.push(`${axis} must be a positive number of feet`);
      continue;
    }
    const source = input.sources[axis];
    if (source !== 'user_measured' && source !== 'user_corrected') {
      errors.push(`${axis} must be confirmed as user_measured or user_corrected`);
      continue;
    }
    meters[axis] = feetToMeters(value);
    measurements[axis] = {
      value_m: meters[axis],
      source,
      note: input.notes?.[axis] ?? null,
    };
  }

  if (errors.length > 0) return { ok: false, errors };

  const dimensions: RoomDimensions = {
    width: measurements.width,
    length: measurements.length,
    height: measurements.height,
  };

  return {
    ok: true,
    request: { dimensions, reference_measurement: null },
    valuesMeters: meters,
  };
}

export interface DimensionDraftPreview {
  /** Valid draft values converted to meters (invalid/empty axes are omitted). */
  valuesMeters: Partial<Record<DimensionAxis, number>>;
  sources: Partial<Record<DimensionAxis, UserMeasurementSource>>;
}

/**
 * Build a live, unapplied preview from the manual draft inputs. Only finite
 * positive feet values are included, converted with the exact 0.3048 factor.
 * This never claims the loaded GLB has been regenerated.
 */
export function buildDimensionDraftPreview(input: {
  widthFeet: string;
  lengthFeet: string;
  heightFeet: string;
  sources: DimensionDraftSources;
}): DimensionDraftPreview | null {
  const raw: Record<DimensionAxis, string> = {
    width: input.widthFeet,
    length: input.lengthFeet,
    height: input.heightFeet,
  };
  const valuesMeters: Partial<Record<DimensionAxis, number>> = {};
  const sources: Partial<Record<DimensionAxis, UserMeasurementSource>> = {};

  for (const axis of ['width', 'length', 'height'] as const) {
    const trimmed = raw[axis].trim();
    const value = trimmed === '' ? Number.NaN : Number(trimmed);
    if (!Number.isFinite(value) || value <= 0) continue;
    const source = input.sources[axis];
    if (source !== 'user_measured' && source !== 'user_corrected') continue;
    valuesMeters[axis] = feetToMeters(value);
    sources[axis] = source;
  }

  return Object.keys(valuesMeters).length > 0 ? { valuesMeters, sources } : null;
}

/** Format a meter value as an input-friendly feet number (up to 4 decimals). */
export function metersToFeetInput(meters: number): string {
  const value = metersToFeet(meters);
  return String(Number(value.toFixed(4)));
}
