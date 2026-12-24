import { useState } from 'react';
import type { VisualAssets } from '../api/types';

interface PanoramaPanelProps {
  visualAssets: VisualAssets | null;
}

/**
 * Optional best-effort 2D panorama display, kept independent from the 3D
 * viewer. Missing panoramas/vision failure is shown honestly.
 */
export function PanoramaPanel({ visualAssets }: PanoramaPanelProps) {
  const [selectedId, setSelectedId] = useState<string | null>(null);

  if (!visualAssets) {
    return (
      <div className="stack">
        <div className="panel-title">Panorama</div>
        <div className="empty-state">No visual-assets artifact is available for this room.</div>
      </div>
    );
  }

  if (!visualAssets.available) {
    return (
      <div className="stack">
        <div className="panel-title">Panorama</div>
        <div className="notice notice--warning">
          Visual assets are unavailable{visualAssets.error ? `: ${visualAssets.error}` : '.'} The 3D
          scene still works using fallback materials.
        </div>
        {visualAssets.warnings.length > 0 && (
          <ul className="warning-list">
            {visualAssets.warnings.map((warning, index) => (
              <li key={`${warning.code}-${index}`}>
                <code>{warning.code}</code> {warning.message}
              </li>
            ))}
          </ul>
        )}
      </div>
    );
  }

  if (visualAssets.panoramas.length === 0) {
    return (
      <div className="stack">
        <div className="panel-title">Panorama</div>
        <div className="empty-state">
          Vision processing completed without a panorama. This is non-fatal and does not block the
          3D scene.
        </div>
      </div>
    );
  }

  const active =
    visualAssets.panoramas.find((panorama) => panorama.panorama_id === selectedId) ??
    visualAssets.panoramas[0];

  return (
    <div className="stack">
      <div className="panel-title-row">
        <span className="panel-title">Panorama</span>
        <span className="muted-xs">best-effort 2D asset</span>
      </div>
      <div className="notice notice--muted">
        Panorama is a best-effort 2D stitch, not a metrically accurate 3D reconstruction. It is
        rendered separately from the 3D viewer.
      </div>
      {visualAssets.panoramas.length > 1 && (
        <div className="segmented" role="group" aria-label="Panorama selection">
          {visualAssets.panoramas.map((panorama) => (
            <button
              key={panorama.panorama_id}
              type="button"
              className={`segmented-button${panorama.panorama_id === active.panorama_id ? ' segmented-button--active' : ''}`}
              onClick={() => setSelectedId(panorama.panorama_id)}
            >
              {panorama.panorama_id}
            </button>
          ))}
        </div>
      )}
      <figure className="panorama-figure">
        <img
          src={active.image.url}
          alt={`Panorama ${active.panorama_id}`}
          style={{ maxWidth: '100%', height: 'auto', display: 'block' }}
        />
        <figcaption className="muted-xs">
          {active.width}×{active.height} px · source frames:{' '}
          {active.source_frame_ids.join(', ')}
        </figcaption>
      </figure>
      {visualAssets.warnings.length > 0 && (
        <div className="warnings-block">
          <div className="panel-subtitle">Visual warnings</div>
          <ul className="warning-list">
            {visualAssets.warnings.map((warning, index) => (
              <li key={`${warning.code}-${index}`}>
                <code>{warning.code}</code> {warning.message}
              </li>
            ))}
          </ul>
        </div>
      )}
      {visualAssets.wall_candidates.length > 0 && (
        <div className="muted-xs">
          {visualAssets.wall_candidates.length} wall candidate image(s) available; wall orientation
          is not established for any of them, so textures are not applied to the 3D mesh.
        </div>
      )}
    </div>
  );
}
