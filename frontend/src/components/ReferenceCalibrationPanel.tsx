import { useEffect, useMemo, useState } from 'react';
import type { ExtractedFrame, PixelPoint, UserMeasurementSource } from '../api/types';
import { buildReferenceCalibration, pixelDistancePx } from '../lib/calibration';
import { feetToMeters, formatFeet } from '../lib/units';
import { FrameInspector } from './FrameInspector';

interface ReferenceCalibrationPanelProps {
  frames: ExtractedFrame[];
  selectedFrameIds: Set<string>;
}

/**
 * Two-point reference calibration on an extracted frame. Validates the shared
 * ReferenceCalibration contract shape; the UI enters feet and converts exactly
 * to meters (1 ft = 0.3048 m). No estimate is fabricated because no estimation
 * API is connected.
 */
export function ReferenceCalibrationPanel({
  frames,
  selectedFrameIds,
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

  function handleFrameChange(frameId: string) {
    setActiveFrameId(frameId);
    setPointA(null);
    setPointB(null);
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
  }

  function resetPoints() {
    setPointA(null);
    setPointB(null);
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
              onChange={(event) => setKnownFeet(event.target.value)}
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
            onChange={(event) => setSource(event.target.value as UserMeasurementSource)}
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
            disabled={!pointA && !pointB}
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
          <div className="muted-xs">
            Draft contract payload only — not persisted. There is no reference-calibration endpoint
            in the current HTTP API table.
          </div>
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

      <div className="notice notice--warning">
        <strong>No estimate generated.</strong> Applying this reference to estimate room dimensions
        requires the backend reconstruction/estimation API, which is not connected in demo mode.
        {' '}
        {knownMeters !== null && `Known length would be ${formatFeet(knownMeters)}.`}
      </div>
    </div>
  );
}
