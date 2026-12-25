import { useEffect, useMemo, useState } from 'react';
import type {
  EstimatedRoomDimensions,
  ExtractedFrame,
  PixelPoint,
  ReferenceCalibration,
  RoomDetail,
  UserMeasurementSource,
} from '../api/types';
import {
  buildReferenceCalibration,
  DIMENSION_AXES,
  pixelDistancePx,
} from '../lib/calibration';
import { feetToMeters, formatFeet, formatFeetNonNegative, formatMeters } from '../lib/units';
import { FrameInspector } from './FrameInspector';
import { ProvenanceBadge } from './ProvenanceBadge';

interface ReferenceCalibrationPanelProps {
  frames: ExtractedFrame[];
  selectedFrameIds: Set<string>;
  room: RoomDetail | null;
  mode: 'demo' | 'live';
  onSubmitReferenceCalibration?: (request: ReferenceCalibration) => Promise<void>;
  onUseEstimateInCalibration?: (dimensions: EstimatedRoomDimensions) => void;
}

/**
 * Two-point reference calibration on an extracted frame. Validates the shared
 * ReferenceCalibration contract shape; the UI enters feet and converts exactly
 * to meters (1 ft = 0.3048 m). In live mode the validated payload is submitted
 * to PUT /api/rooms/{room_id}/reference-calibration through the App handler.
 */
export function ReferenceCalibrationPanel({
  frames,
  selectedFrameIds,
  room,
  mode,
  onSubmitReferenceCalibration,
  onUseEstimateInCalibration,
}: ReferenceCalibrationPanelProps) {
  const defaultFrameId = useMemo(() => {
    const firstSelected = frames.find((frame) => selectedFrameIds.has(frame.frame_id));
    return (firstSelected ?? frames[0])?.frame_id ?? null;
  }, [frames, selectedFrameIds]);

  const [activeFrameId, setActiveFrameId] = useState<string | null>(defaultFrameId);
  const [pointA, setPointA] = useState<PixelPoint | null>(null);
  const [pointB, setPointB] = useState<PixelPoint | null>(null);
  const [knownFeet, setKnownFeet] = useState('3');
  const [source, setSource] = useState<UserMeasurementSource>('user_measured');
  const [label, setLabel] = useState('Reference distance');
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [submitSuccess, setSubmitSuccess] = useState<string | null>(null);

  useEffect(() => {
    if (!frames.some((frame) => frame.frame_id === activeFrameId)) {
      setActiveFrameId(defaultFrameId);
      setPointA(null);
      setPointB(null);
    }
  }, [frames, activeFrameId, defaultFrameId]);

  const activeFrame = useMemo(
    () => frames.find((frame) => frame.frame_id === activeFrameId) ?? null,
    [frames, activeFrameId],
  );

  const knownFeetNumber = knownFeet.trim() === '' ? Number.NaN : Number(knownFeet);
  const knownMeters =
    Number.isFinite(knownFeetNumber) && knownFeetNumber > 0
      ? feetToMeters(knownFeetNumber)
      : null;

  const validation = useMemo(
    () =>
      buildReferenceCalibration({
        frame: activeFrame,
        pointA,
        pointB,
        knownFeet,
        source,
        label: label.trim() === '' ? null : label.trim(),
      }),
    [activeFrame, pointA, pointB, knownFeet, source, label],
  );

  const showErrors = pointA !== null && pointB !== null;
  const persistedReference = room?.reference_calibration ?? null;
  const estimation = room?.room_estimation ?? null;
  const estimateDimensions =
    estimation?.available && estimation.dimensions ? estimation.dimensions : null;

  function handleFrameChange(frameId: string) {
    setActiveFrameId(frameId);
    setPointA(null);
    setPointB(null);
    setSubmitError(null);
    setSubmitSuccess(null);
  }

  function handleImageClick(point: PixelPoint) {
    if (!pointA) {
      setPointA(point);
    } else if (!pointB) {
      setPointB(point);
    } else {
      // Third click starts a fresh selection.
      setPointA(point);
      setPointB(null);
    }
    setSubmitError(null);
    setSubmitSuccess(null);
  }

  function resetPoints() {
    setPointA(null);
    setPointB(null);
    setSubmitError(null);
    setSubmitSuccess(null);
  }

  async function handleSubmit() {
    if (submitting || !validation.ok) return;
    if (!onSubmitReferenceCalibration) {
      setSubmitError('Saving a reference calibration is unavailable because no backend handler is connected.');
      return;
    }
    setSubmitting(true);
    setSubmitError(null);
    setSubmitSuccess(null);
    try {
      await onSubmitReferenceCalibration(validation.calibration);
      setSubmitSuccess(
        'Reference calibration saved. Any room estimate below is an unverified visual estimate; manual confirmation is still required.',
      );
    } catch (error) {
      setSubmitError(error instanceof Error ? error.message : String(error));
    } finally {
      setSubmitting(false);
    }
  }

  const distancePx = pointA && pointB ? pixelDistancePx(pointA, pointB) : null;

  return (
    <div className="stack">
      <div className="panel-title-row">
        <span className="panel-title">Frames & two-point reference</span>
        <span className="muted-xs">{frames.length} frames</span>
      </div>
      <div className="notice notice--muted">
        Click two points on the frame, then enter the real-world distance between them in feet.
        Contract values are stored in meters using exactly 1 ft = 0.3048 m.
      </div>

      <FrameInspector
        frames={frames}
        selectedFrameIds={selectedFrameIds}
        activeFrameId={activeFrameId}
        onActiveFrameChange={handleFrameChange}
        pointA={pointA}
        pointB={pointB}
        onImageClick={handleImageClick}
        clickEnabled
      />

      <div className="form-card">
        <div className="form-row">
          <label htmlFor="reference-feet">Known distance (feet)</label>
          <div className="input-with-unit">
            <input
              id="reference-feet"
              type="number"
              min="0"
              step="0.01"
              inputMode="decimal"
              value={knownFeet}
              onChange={(event) => {
                setKnownFeet(event.target.value);
                setSubmitError(null);
                setSubmitSuccess(null);
              }}
              data-testid="reference-feet"
            />
            <span>ft</span>
          </div>
          <div className="muted-xs">
            {knownMeters !== null
              ? `= ${knownMeters.toFixed(4)} m (exact × 0.3048)`
              : 'Enter a positive length in feet'}
          </div>
        </div>

        <div className="form-row">
          <label htmlFor="reference-source">Provenance</label>
          <select
            id="reference-source"
            value={source}
            onChange={(event) => {
              setSource(event.target.value as UserMeasurementSource);
              setSubmitSuccess(null);
            }}
          >
            <option value="user_measured">user_measured — user measured</option>
            <option value="user_corrected">user_corrected — user corrected</option>
          </select>
        </div>

        <div className="form-row">
          <label htmlFor="reference-label">Label (optional)</label>
          <input
            id="reference-label"
            type="text"
            value={label}
            maxLength={80}
            onChange={(event) => setLabel(event.target.value)}
          />
        </div>

        <div className="form-actions">
          <button
            type="button"
            className="btn btn--ghost btn--small"
            onClick={resetPoints}
            disabled={!pointA && !pointB || submitting}
          >
            Reset points
          </button>
          <span className="muted-xs">
            {distancePx !== null ? `${distancePx.toFixed(1)} px between A and B` : 'Points not set'}
          </span>
        </div>
      </div>

      {!pointA || !pointB ? (
        <div className="notice notice--info">
          {!activeFrame
            ? 'Select a frame first.'
            : !pointA
              ? 'Click the frame to place point A.'
              : 'Click the frame again to place point B.'}
        </div>
      ) : validation.ok ? (
        <div className="validation-card validation-card--ok" data-testid="reference-valid">
          <div className="validation-title">ReferenceCalibration validated</div>
          <dl className="kv-list kv-list--compact">
            <div>
              <dt>Frame</dt>
              <dd>{validation.calibration.frame_id}</dd>
            </div>
            <div>
              <dt>Known length</dt>
              <dd>
                {knownFeetNumber.toFixed(2)} ft = {validation.knownLengthMeters.toFixed(4)} m
              </dd>
            </div>
            <div>
              <dt>Pixel distance</dt>
              <dd>{validation.pixelDistancePx.toFixed(2)} px</dd>
            </div>
            <div>
              <dt>Source</dt>
              <dd>{validation.calibration.source}</dd>
            </div>
          </dl>
          <div className="contract-label">ReferenceCalibration payload (meters)</div>
          <pre className="code-block" data-testid="reference-contract">
            {JSON.stringify(validation.calibration, null, 2)}
          </pre>
          {mode === 'live' ? (
            <div className="form-actions">
              <button
                type="button"
                className="btn btn--primary btn--small"
                onClick={() => void handleSubmit()}
                disabled={submitting || !onSubmitReferenceCalibration}
                data-testid="apply-reference"
              >
                {submitting ? 'Saving reference & estimating…' : 'Save reference & estimate'}
              </button>
              <span className="muted-xs">
                PUT /api/rooms/{room?.room_id ?? '{room_id}'}/reference-calibration
              </span>
            </div>
          ) : (
            <div className="muted-xs">
              Draft contract payload only — not persisted. Saving requires the FastAPI backend;
              demo mode only validates locally.
            </div>
          )}
        </div>
      ) : (
        showErrors && (
          <div className="inline-error" role="alert" data-testid="reference-errors">
            {validation.errors.map((error) => (
              <div key={error}>{error}</div>
            ))}
          </div>
        )
      )}

      {submitError && (
        <div className="inline-error" role="alert" data-testid="reference-submit-error">
          {submitError}
        </div>
      )}

      {submitSuccess && (
        <div className="notice notice--info" data-testid="reference-submit-success">
          {submitSuccess}
        </div>
      )}

      {persistedReference && (
        <div className="form-card" data-testid="persisted-reference">
          <div className="form-card-title">Stored reference calibration</div>
          <dl className="kv-list kv-list--compact">
            <div>
              <dt>Frame</dt>
              <dd>{persistedReference.frame_id}</dd>
            </div>
            <div>
              <dt>Known length</dt>
              <dd>
                {formatFeet(persistedReference.known_length_m)} (
                {formatMeters(persistedReference.known_length_m)})
              </dd>
            </div>
            <div>
              <dt>Provenance</dt>
              <dd>
                <ProvenanceBadge source={persistedReference.source} compact />
              </dd>
            </div>
            {persistedReference.label && (
              <div>
                <dt>Label</dt>
                <dd>{persistedReference.label}</dd>
              </div>
            )}
          </dl>
        </div>
      )}

      {estimateDimensions ? (
        <div className="form-card vision-estimate-card" data-testid="reference-estimate">
          <div className="form-card-title">
            Estimated dimensions (unverified visual estimate){' '}
            <ProvenanceBadge source="vision_estimated" compact />
          </div>
          <div className="inline-warning">
            These values are <code>vision_estimated</code> and <code>verified=false</code>. They
            never satisfy the scene calibration requirement — confirm them explicitly in the
            Calibrate tab before generating a scene.
          </div>
          <div className="vision-estimate-grid">
            {DIMENSION_AXES.map(({ key, label: axisLabel }) => {
              const estimate = estimateDimensions[key];
              return (
                <div key={key}>
                  <div className="muted-xs">{axisLabel}</div>
                  <div>{formatFeet(estimate.value_m)}</div>
                  <div className="muted-xs">
                    ± {formatFeetNonNegative(estimate.uncertainty_m)} ·{' '}
                    {formatMeters(estimate.value_m)}
                  </div>
                </div>
              );
            })}
          </div>
          {typeof estimation?.points_used === 'number' && (
            <div className="muted-xs">
              {estimation.points_used} of {estimation.points_total} reconstructed point(s) used.
            </div>
          )}
          {onUseEstimateInCalibration && (
            <div className="form-actions">
              <button
                type="button"
                className="btn btn--ghost btn--small"
                onClick={() => onUseEstimateInCalibration(estimateDimensions)}
                data-testid="use-reference-estimate"
              >
                Apply to calibration form (confirm as user)
              </button>
            </div>
          )}
        </div>
      ) : estimation && !estimation.available ? (
        <div className="notice notice--warning" data-testid="reference-estimate-unavailable">
          <strong>Room estimation unavailable.</strong>{' '}
          {estimation.error ?? 'No reliable estimate was produced from this reference.'} The
          reference was still processed; manual dimensions remain required.
        </div>
      ) : (
        <div className="notice notice--muted" data-testid="reference-no-estimate">
          {mode === 'demo'
            ? 'No room estimation artifact is present in the demo assets. Saving a reference requires the FastAPI backend.'
            : 'No room estimate yet. Save a valid two-point reference to request an unverified visual estimate; manual dimensions remain required either way.'}
        </div>
      )}

      <div className="notice notice--warning">
        <strong>Estimates are unverified.</strong> A single reference measurement is stored as
        calibration context and is never automatically extrapolated into confirmed dimensions.
        {knownMeters !== null && ` Known length: ${formatFeet(knownMeters)}.`}
      </div>
    </div>
  );
}
