import type { RoomDimensions } from '../api/types';
import type { DimensionDraftPreview } from '../lib/calibration';
import type { SceneBounds } from '../lib/scene';
import { formatFeet } from '../lib/units';

interface FloorPlanProps {
  bounds: SceneBounds | null;
  sceneDimensions: RoomDimensions | null;
  draftPreview?: DimensionDraftPreview | null;
}

/**
 * Top-down 2D floor plan derived from the actual loaded GLB bounds when
 * available, otherwise from the generated scene metadata. When the user edits
 * the calibration draft, valid draft values are previewed here and explicitly
 * marked as unapplied; the loaded GLB is never modified.
 */
export function FloorPlan({ bounds, sceneDimensions, draftPreview = null }: FloorPlanProps) {
  const draftWidthM = draftPreview?.valuesMeters.width;
  const draftLengthM = draftPreview?.valuesMeters.length;
  const draftActive = draftWidthM !== undefined || draftLengthM !== undefined;
  const widthM = draftWidthM ?? bounds?.widthM ?? sceneDimensions?.width.value_m ?? null;
  const lengthM = draftLengthM ?? bounds?.lengthM ?? sceneDimensions?.length.value_m ?? null;

  if (widthM === null || lengthM === null) {
    return (
      <section className="panel floorplan-panel" aria-label="Floor plan">
        <div className="panel-title">Floor plan</div>
        <div className="empty-state">No scene dimensions available yet.</div>
      </section>
    );
  }

  const pad = 42;
  const viewW = 300;
  const viewH = 180;
  const drawW = viewW - pad * 2;
  const drawH = viewH - pad * 2;
  const scale = Math.min(drawW / widthM, drawH / lengthM);
  const roomW = widthM * scale;
  const roomH = lengthM * scale;
  const x0 = (viewW - roomW) / 2;
  const y0 = (viewH - roomH) / 2;

  // Coordinate convention: X = width (horizontal), Z = length (vertical, top-down).
  // wall_z_min is at z = 0 (top of drawing), wall_z_max at z = length (bottom).
  return (
    <section className="panel floorplan-panel" aria-label="Floor plan">
      <div className="panel-title-row">
        <span className="panel-title">Floor plan</span>
        <span className="muted-xs">
          {draftActive
            ? 'draft preview · GLB unchanged'
            : bounds
              ? 'derived from GLB bounds'
              : 'from scene metadata'}
        </span>
      </div>
      <svg
        className="floorplan-svg"
        viewBox={`0 0 ${viewW} ${viewH}`}
        role="img"
        aria-label={`Floor plan ${formatFeet(widthM)} by ${formatFeet(lengthM)}`}
        data-testid="floorplan-svg"
      >
        <defs>
          <pattern id="fp-grid" width="10" height="10" patternUnits="userSpaceOnUse">
            <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#1d2a38" strokeWidth="0.5" />
          </pattern>
        </defs>
        <rect x="0" y="0" width={viewW} height={viewH} fill="url(#fp-grid)" opacity="0.6" />

        <rect
          x={x0}
          y={y0}
          width={roomW}
          height={roomH}
          className="floorplan-room"
          data-testid="floorplan-room"
        />
        <text x={x0 + roomW / 2} y={y0 - 6} textAnchor="middle" className="fp-wall-label">
          wall_z_min
        </text>
        <text x={x0 + roomW / 2} y={y0 + roomH + 13} textAnchor="middle" className="fp-wall-label">
          wall_z_max
        </text>
        <text
          x={x0 - 6}
          y={y0 + roomH / 2}
          textAnchor="middle"
          className="fp-wall-label"
          transform={`rotate(-90 ${x0 - 6} ${y0 + roomH / 2})`}
        >
          wall_x_min
        </text>
        <text
          x={x0 + roomW + 9}
          y={y0 + roomH / 2}
          textAnchor="middle"
          className="fp-wall-label"
          transform={`rotate(90 ${x0 + roomW + 9} ${y0 + roomH / 2})`}
        >
          wall_x_max
        </text>

        {/* Dimension line: width (X) */}
        <line
          x1={x0}
          y1={viewH - 12}
          x2={x0 + roomW}
          y2={viewH - 12}
          className="fp-dim-line"
        />
        <line x1={x0} y1={viewH - 16} x2={x0} y2={viewH - 8} className="fp-dim-line" />
        <line
          x1={x0 + roomW}
          y1={viewH - 16}
          x2={x0 + roomW}
          y2={viewH - 8}
          className="fp-dim-line"
        />
        <text
          x={x0 + roomW / 2}
          y={viewH - 16}
          textAnchor="middle"
          className="fp-dim-label"
          data-testid="floorplan-width-label"
        >
          {formatFeet(widthM)} (X)
        </text>

        {/* Dimension line: length (Z) */}
        <line
          x1={viewW - 10}
          y1={y0}
          x2={viewW - 10}
          y2={y0 + roomH}
          className="fp-dim-line"
        />
        <line x1={viewW - 14} y1={y0} x2={viewW - 6} y2={y0} className="fp-dim-line" />
        <line
          x1={viewW - 14}
          y1={y0 + roomH}
          x2={viewW - 6}
          y2={y0 + roomH}
          className="fp-dim-line"
        />
        <text
          x={viewW - 4}
          y={y0 + roomH / 2}
          textAnchor="middle"
          className="fp-dim-label"
          transform={`rotate(90 ${viewW - 4} ${y0 + roomH / 2})`}
          data-testid="floorplan-length-label"
        >
          {formatFeet(lengthM)} (Z)
        </text>
      </svg>
      {draftActive && (
        <div className="muted-xs" data-testid="floorplan-draft-notice">
          Preview uses unapplied draft dimensions; the loaded GLB geometry is unchanged.
        </div>
      )}
    </section>
  );
}
