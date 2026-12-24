import type { RoomDimensions } from '../api/types';
import { DIMENSION_AXES, type DimensionDraftPreview } from '../lib/calibration';
import { boundsMatchSceneDimensions, type SceneBounds } from '../lib/scene';
import { formatFeet, formatMeters } from '../lib/units';
import { ProvenanceBadge } from './ProvenanceBadge';

interface DimensionStripProps {
  sceneDimensions: RoomDimensions | null;
  bounds: SceneBounds | null;
  draftPreview?: DimensionDraftPreview | null;
}

/**
 * Dimension summary. Normal display uses actual loaded GLB bounds when
 * measured (with provenance from generated scene metadata). When draft values
 * exist they are previewed here, clearly marked as draft and without claiming
 * the loaded GLB was regenerated.
 */
export function DimensionStrip({
  sceneDimensions,
  bounds,
  draftPreview = null,
}: DimensionStripProps) {
  if (!sceneDimensions && !bounds) {
    return (
      <section className="panel dimension-panel" aria-label="Room dimensions">
        <div className="panel-title">Dimensions</div>
        <div className="empty-state">No generated scene loaded.</div>
      </section>
    );
  }

  const glbMatches =
    bounds && sceneDimensions ? boundsMatchSceneDimensions(bounds, sceneDimensions) : null;
  const hasDraft = draftPreview !== null && Object.keys(draftPreview.valuesMeters).length > 0;

  return (
    <section className="panel dimension-panel" aria-label="Room dimensions">
      <div className="panel-title-row">
        <span className="panel-title">Room dimensions</span>
        <span className="muted-xs">
          {hasDraft
            ? 'draft preview · GLB unchanged'
            : `${bounds ? 'GLB bounds' : 'generated scene metadata'}${
                bounds && sceneDimensions && glbMatches === true ? ' · matches metadata' : ''
              }`}
        </span>
      </div>
      <div className="dimension-cards">
        {DIMENSION_AXES.map(({ key, short, label, description }) => {
          const measurement = sceneDimensions?.[key] ?? null;
          const draftValueM = draftPreview?.valuesMeters[key];
          const draftSource = draftPreview?.sources[key];
          const boundValue =
            bounds === null
              ? null
              : key === 'width'
                ? bounds.widthM
                : key === 'length'
                  ? bounds.lengthM
                  : bounds.heightM;
          const valueM = draftValueM ?? boundValue ?? measurement?.value_m ?? null;
          if (valueM === null) return null;
          const source = draftSource ?? measurement?.source ?? null;
          return (
            <div
              className={`dimension-card${draftValueM !== undefined ? ' dimension-card--draft' : ''}`}
              key={key}
              data-draft={draftValueM !== undefined ? 'true' : undefined}
            >
              <div className="dimension-card-top">
                <span className="dimension-axis">{short}</span>
                <span className="dimension-label">{label}</span>
              </div>
              <div className="dimension-value">{formatFeet(valueM)}</div>
              <div className="dimension-meta">
                <span>{formatMeters(valueM)}</span>
                <span className="muted-xs">{description}</span>
              </div>
              <div className="dimension-provenance">
                {source ? (
                  <>
                    <ProvenanceBadge source={source} compact />
                    {draftValueM !== undefined && <span className="muted-xs">draft</span>}
                  </>
                ) : (
                  <span className="muted-xs">from GLB bounds</span>
                )}
              </div>
            </div>
          );
        })}
      </div>
      {hasDraft ? (
        <div className="muted-xs" data-testid="dimension-draft-notice">
          Draft preview from unapplied feet inputs; the loaded GLB remains at its generated
          dimensions.
        </div>
      ) : (
        bounds &&
        sceneDimensions &&
        glbMatches === false && (
          <div className="inline-warning">
            GLB bounds differ from room_scene.json metadata beyond 1 cm tolerance.
          </div>
        )
      )}
    </section>
  );
}
