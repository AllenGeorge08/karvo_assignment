import { useEffect, useMemo, useState } from 'react';
import type {
  CalibrationRequest,
  DimensionAxis,
  EstimatedRoomDimensions,
  RoomDetail,
  RoomDimensions,
  RoomScene,
  UserMeasurementSource,
} from '../api/types';
import {
  buildCalibrationDraft,
  buildDimensionDraftPreview,
  DIMENSION_AXES,
  metersToFeetInput,
  type CalibrationDraftResult,
  type DimensionDraftFeet,
  type DimensionDraftPreview,
  type DimensionDraftSources,
} from '../lib/calibration';
import { formatFeet, formatFeetNonNegative, formatMeters } from '../lib/units';
import { ProvenanceBadge, isUserSource } from './ProvenanceBadge';

export interface EstimateDraftSeed {
  dimensions: EstimatedRoomDimensions;
  nonce: number;
}

interface CalibrationPanelProps {
  room: RoomDetail | null;
  scene: RoomScene | null;
  mode: 'demo' | 'live';
  onDraftPreviewChange?: (preview: DimensionDraftPreview | null) => void;
  onApplyCalibration?: (request: CalibrationRequest) => Promise<void>;
  estimateToApply?: EstimateDraftSeed | null;
  onEstimateSeedApplied?: (nonce: number) => void;
}

function initialDraft(dimensions: RoomDimensions | null): {
  feet: DimensionDraftFeet;
  sources: DimensionDraftSources;
} {
  if (!dimensions) {
    return {
      feet: { width: '', length: '', height: '' },
      sources: { width: 'user_measured', length: 'user_measured', height: 'user_measured' },
    };
  }
  const feet = {} as DimensionDraftFeet;
  const sources = {} as DimensionDraftSources;
  for (const axis of ['width', 'length', 'height'] as const) {
    feet[axis] = metersToFeetInput(dimensions[axis].value_m);
    const source = dimensions[axis].source;
    sources[axis] = isUserSource(source) ? (source as UserMeasurementSource) : 'user_measured';
  }
  return { feet, sources };
}

export function CalibrationPanel({
  room,
  scene,
  mode,
  onDraftPreviewChange,
  onApplyCalibration,
  estimateToApply,
  onEstimateSeedApplied,
}: CalibrationPanelProps) {
  const sceneDimensions = scene?.dimensions ?? null;
  const baselineDimensions = sceneDimensions ?? room?.calibration?.dimensions ?? null;
  const baseline = useMemo(() => initialDraft(baselineDimensions), [baselineDimensions]);

  const [feet, setFeet] = useState<DimensionDraftFeet>(baseline.feet);
  const [sources, setSources] = useState<DimensionDraftSources>(baseline.sources);
  const [validation, setValidation] = useState<CalibrationDraftResult | null>(null);
  const [draftDirty, setDraftDirty] = useState(false);
  const [applyBusy, setApplyBusy] = useState(false);
  const [applyError, setApplyError] = useState<string | null>(null);

  useEffect(() => {
    setFeet(baseline.feet);
    setSources(baseline.sources);
    setValidation(null);
    setDraftDirty(false);
    setApplyError(null);
  }, [baseline]);

  useEffect(() => {
    if (!onDraftPreviewChange) return;
    onDraftPreviewChange(
      draftDirty
        ? buildDimensionDraftPreview({
            widthFeet: feet.width,
            lengthFeet: feet.length,
            heightFeet: feet.height,
            sources,
          })
        : null,
    );
  }, [draftDirty, feet, sources, onDraftPreviewChange]);

  const estimation = room?.room_estimation ?? null;
  const visionEstimate = estimation?.available && estimation.dimensions ? estimation.dimensions : null;

  function updateValue(axis: DimensionAxis, value: string) {
    setFeet((previous) => ({ ...previous, [axis]: value }));
    // Editing a prefilled value is a user correction by default; the source
    // selector still lets the user mark it as a fresh user_measured value.
    setSources((previous) => ({ ...previous, [axis]: 'user_corrected' }));
    setDraftDirty(true);
    setValidation(null);
    setApplyError(null);
  }

  function updateSource(axis: DimensionAxis, source: UserMeasurementSource) {
    setSources((previous) => ({ ...previous, [axis]: source }));
    setDraftDirty(true);
    setValidation(null);
    setApplyError(null);
  }

  function resetDraft() {
    setFeet(baseline.feet);
    setSources(baseline.sources);
    setValidation(null);
    setDraftDirty(false);
    setApplyError(null);
  }

  function applyEstimateDraft(dimensions: EstimatedRoomDimensions) {
    setFeet({
      width: metersToFeetInput(dimensions.width.value_m),
      length: metersToFeetInput(dimensions.length.value_m),
      height: metersToFeetInput(dimensions.height.value_m),
    });
    // Accepting a visual estimate requires explicit user confirmation.
    setSources({ width: 'user_corrected', length: 'user_corrected', height: 'user_corrected' });
    setDraftDirty(true);
    setValidation(null);
    setApplyError(null);
  }

  useEffect(() => {
    if (!estimateToApply) return;
    applyEstimateDraft(estimateToApply.dimensions);
    onEstimateSeedApplied?.(estimateToApply.nonce);
    // Only apply when a new explicit seed from the reference panel arrives.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [estimateToApply?.nonce]);

  function useVisionEstimate() {
    if (!visionEstimate) return;
    applyEstimateDraft(visionEstimate);
  }

  function handleValidate() {
    setApplyError(null);
    setValidation(
      buildCalibrationDraft({
        widthFeet: feet.width,
        lengthFeet: feet.length,
        heightFeet: feet.height,
        sources,
      }),
    );
  }

  async function handleApply() {
    if (applyBusy) return;
    const result = buildCalibrationDraft({
      widthFeet: feet.width,
      lengthFeet: feet.length,
      heightFeet: feet.height,
      sources,
    });
    setValidation(result);
    setApplyError(null);
    if (!result.ok) return;
    if (!onApplyCalibration) {
      setApplyError('Saving calibration is unavailable because no backend handler is connected.');
      return;
    }
    setApplyBusy(true);
    try {
      await onApplyCalibration(result.request);
    } catch (error) {
      setApplyError(error instanceof Error ? error.message : String(error));
    } finally {
      setApplyBusy(false);
    }
  }

  return (
    <div className="stack">
      <div className="panel-title-row">
        <span className="panel-title">Dimension calibration</span>
        <span className="muted-xs">draft · feet input</span>
      </div>

      <div className="provenance-legend">
        <div>
          <ProvenanceBadge source="vision_estimated" compact /> unverified visual estimate
        </div>
        <div>
          <ProvenanceBadge source="user_measured" compact /> user-entered measurement
        </div>
        <div>
          <ProvenanceBadge source="user_corrected" compact /> user-corrected value
        </div>
      </div>

      {sceneDimensions ? (
        <div className="form-card">
          <div className="form-card-title">Generated scene measurements</div>
          {DIMENSION_AXES.map(({ key, label }) => {
            const measurement = sceneDimensions[key];
            return (
              <div className="scene-measurement-row" key={key}>
                <span className="scene-measurement-label">{label}</span>
                <span className="scene-measurement-value">{formatFeet(measurement.value_m)}</span>
                <span className="muted-xs">{formatMeters(measurement.value_m)}</span>
                <ProvenanceBadge source={measurement.source} compact />
              </div>
            );
          })}
          {DIMENSION_AXES.some(({ key }) => sceneDimensions[key].source === 'vision_estimated') && (
            <div className="inline-warning">
              This scene contains vision-estimated dimensions. They are unverified and must be
              confirmed as user_measured/user_corrected before calibration.
            </div>
          )}
          <div className="muted-xs">
            Generated scene metadata is stored in meters and rendered in feet. Editing the draft
            below previews changes in the dimension cards and floor plan, but does not modify the
            loaded GLB geometry until the scene is regenerated by the backend.
          </div>
        </div>
      ) : (
        <div className="empty-state">No generated scene metadata available.</div>
      )}

      {visionEstimate ? (
        <div className="form-card vision-estimate-card">
          <div className="form-card-title">
            Vision estimate (unverified) <ProvenanceBadge source="vision_estimated" compact />
          </div>
          <div className="vision-estimate-grid">
            {DIMENSION_AXES.map(({ key, label }) => {
              const estimate = visionEstimate[key];
              return (
                <div key={key}>
                  <div className="muted-xs">{label}</div>
                  <div>{formatFeet(estimate.value_m)}</div>
                  <div className="muted-xs">
                    ± {formatFeetNonNegative(estimate.uncertainty_m)}
                  </div>
                </div>
              );
            })}
          </div>
          <div className="form-actions">
            <button type="button" className="btn btn--ghost btn--small" onClick={useVisionEstimate}>
              Use estimate as draft (confirms as user)
            </button>
          </div>
        </div>
      ) : (
        <div className="notice notice--muted">
          {estimation && !estimation.available
            ? `Vision estimate unavailable: ${estimation.error ?? 'no reliable estimate produced'}. Manual measurements are required.`
            : mode === 'demo'
              ? 'No vision estimate artifact is present in the demo assets. Reference-based estimation requires the FastAPI backend.'
              : 'No vision estimate yet. Submit a two-point reference in the Frames tab to request an unverified estimate; manual dimensions remain required.'}
        </div>
      )}

      <div className="form-card">
        <div className="form-card-title">Manual draft (user-confirmed values)</div>
        {DIMENSION_AXES.map(({ key, label, description }) => {
          const numeric = feet[key].trim() === '' ? Number.NaN : Number(feet[key]);
          const meters = Number.isFinite(numeric) && numeric > 0 ? numeric * 0.3048 : null;
          return (
            <div className="draft-row" key={key}>
              <label htmlFor={`draft-${key}`}>
                {label} <span className="muted-xs">{description}</span>
              </label>
              <div className="draft-inputs">
                <div className="input-with-unit">
                  <input
                    id={`draft-${key}`}
                    type="number"
                    min="0"
                    step="0.01"
                    inputMode="decimal"
                    value={feet[key]}
                    onChange={(event) => updateValue(key, event.target.value)}
                    data-testid={`draft-${key}`}
                  />
                  <span>ft</span>
                </div>
                <select
                  aria-label={`${label} provenance`}
                  value={sources[key]}
                  onChange={(event) =>
                    updateSource(key, event.target.value as UserMeasurementSource)
                  }
                >
                  <option value="user_measured">user_measured</option>
                  <option value="user_corrected">user_corrected</option>
                </select>
              </div>
              <div className="muted-xs">
                {meters !== null ? `= ${meters.toFixed(4)} m` : 'positive feet value required'}
              </div>
            </div>
          );
        })}

        <div className="form-actions">
          <button
            type="button"
            className="btn btn--primary btn--small"
            onClick={handleValidate}
            data-testid="validate-calibration"
          >
            Validate draft
          </button>
          {mode === 'live' && (
            <button
              type="button"
              className="btn btn--primary btn--small"
              onClick={() => void handleApply()}
              disabled={applyBusy || !room}
              data-testid="apply-calibration"
            >
              {applyBusy ? 'Saving calibration & generating GLB…' : 'Save calibration & generate GLB'}
            </button>
          )}
          <button
            type="button"
            className="btn btn--ghost btn--small"
            onClick={resetDraft}
            disabled={applyBusy}
          >
            Reset to scene values
          </button>
        </div>

        <div className="muted-xs">
          Edited fields default to <code>user_corrected</code>; switch to <code>user_measured</code>{' '}
          if entering a fresh measurement. Valid draft values update the dimension cards and floor
          plan immediately as an unapplied preview; the loaded GLB geometry is unchanged.
        </div>
      </div>

      {validation && (
        validation.ok ? (
          <div className="validation-card validation-card--ok" data-testid="calibration-valid">
            <div className="validation-title">CalibrationRequest draft validated</div>
            <pre className="code-block">{JSON.stringify(validation.request, null, 2)}</pre>
            <div className="muted-xs">
              {mode === 'demo'
                ? 'Draft only — not saved. PUT /api/rooms/{room_id}/calibration requires the backend API, which is not connected; the preview continues to show the generated GLB.'
                : 'Draft validated in the browser. Use "Save calibration & generate GLB" to persist it and regenerate the scene.'}
            </div>
          </div>
        ) : (
          <div className="inline-error" role="alert" data-testid="calibration-errors">
            {validation.errors.map((error) => (
              <div key={error}>{error}</div>
            ))}
          </div>
        )
      )}

      {applyError && (
        <div className="inline-error" role="alert" data-testid="calibration-apply-error">
          {applyError}
        </div>
      )}

      <div className="notice notice--muted">
        Two-point reference measurement is in the <strong>Frames</strong> tab. Per the calibration
        contract, a single reference is stored as context and is never extrapolated into all room
        dimensions.
      </div>
    </div>
  );
}
