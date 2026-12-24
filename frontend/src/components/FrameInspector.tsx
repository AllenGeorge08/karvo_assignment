import { useMemo, useRef, type MouseEvent } from 'react';
import type { ExtractedFrame, PixelPoint } from '../api/types';

interface FrameInspectorProps {
  frames: ExtractedFrame[];
  selectedFrameIds: Set<string>;
  activeFrameId: string | null;
  onActiveFrameChange: (frameId: string) => void;
  pointA: PixelPoint | null;
  pointB: PixelPoint | null;
  onImageClick?: (point: PixelPoint) => void;
  clickEnabled?: boolean;
}

export function FrameInspector({
  frames,
  selectedFrameIds,
  activeFrameId,
  onActiveFrameChange,
  pointA,
  pointB,
  onImageClick,
  clickEnabled = false,
}: FrameInspectorProps) {
  const previewRef = useRef<HTMLDivElement | null>(null);
  const activeFrame = useMemo(
    () => frames.find((frame) => frame.frame_id === activeFrameId) ?? null,
    [frames, activeFrameId],
  );

  function handlePreviewClick(event: MouseEvent<HTMLDivElement>) {
    if (!clickEnabled || !onImageClick || !activeFrame) return;
    const element = previewRef.current;
    if (!element) return;
    const rect = element.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = ((event.clientX - rect.left) / rect.width) * activeFrame.width;
    const y = ((event.clientY - rect.top) / rect.height) * activeFrame.height;
    onImageClick({
      x_px: Number(Math.min(Math.max(x, 0), activeFrame.width).toFixed(1)),
      y_px: Number(Math.min(Math.max(y, 0), activeFrame.height).toFixed(1)),
    });
  }

  if (frames.length === 0) {
    return <div className="empty-state">No extracted frames were provided by the video stage.</div>;
  }

  return (
    <div className="frame-inspector">
      <div className="frame-gallery" aria-label="Extracted frames">
        {frames.map((frame) => {
          const keyframe = selectedFrameIds.has(frame.frame_id);
          const active = frame.frame_id === activeFrameId;
          return (
            <button
              key={frame.frame_id}
              type="button"
              className={`frame-thumb${active ? ' frame-thumb--active' : ''}`}
              onClick={() => onActiveFrameChange(frame.frame_id)}
              title={`${frame.frame_id} · t=${frame.timestamp_s.toFixed(1)}s · blur=${frame.blur_score.toFixed(0)}`}
              data-testid={`frame-thumb-${frame.frame_id}`}
            >
              <img src={frame.image.url} alt={frame.frame_id} loading="lazy" draggable={false} />
              <span className="frame-thumb-label">
                {frame.frame_id.replace('frame_', '')}
                {keyframe && <span className="keyframe-dot" title="Selected keyframe" />}
              </span>
            </button>
          );
        })}
      </div>

      {activeFrame ? (
        <>
          <div className="frame-meta">
            <span className="frame-id">{activeFrame.frame_id}</span>
            <span>t = {activeFrame.timestamp_s.toFixed(2)} s</span>
            <span>
              {activeFrame.width}×{activeFrame.height} px
            </span>
            <span>blur {activeFrame.blur_score.toFixed(1)}</span>
            {selectedFrameIds.has(activeFrame.frame_id) ? (
              <span className="tag tag--keyframe">keyframe</span>
            ) : (
              <span className="tag">extracted only</span>
            )}
          </div>
          <div
            ref={previewRef}
            className={`frame-preview${clickEnabled ? ' frame-preview--clickable' : ''}`}
            onClick={handlePreviewClick}
            data-testid="frame-preview"
          >
            <img
              src={activeFrame.image.url}
              alt={`Extracted frame ${activeFrame.frame_id}`}
              width={activeFrame.width}
              height={activeFrame.height}
              draggable={false}
            />
            <svg
              className="frame-overlay"
              viewBox={`0 0 ${activeFrame.width} ${activeFrame.height}`}
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              {pointA && pointB && (
                <line
                  x1={pointA.x_px}
                  y1={pointA.y_px}
                  x2={pointB.x_px}
                  y2={pointB.y_px}
                  className="overlay-line"
                  strokeWidth={Math.max(2, activeFrame.width / 180)}
                />
              )}
              {[pointA, pointB].map((point, index) =>
                point ? (
                  <g key={index}>
                    <circle
                      cx={point.x_px}
                      cy={point.y_px}
                      r={Math.max(5, activeFrame.width / 55)}
                      className={`overlay-point overlay-point--${index === 0 ? 'a' : 'b'}`}
                      strokeWidth={Math.max(2, activeFrame.width / 200)}
                    />
                    <text
                      x={point.x_px + Math.max(7, activeFrame.width / 40)}
                      y={point.y_px - Math.max(5, activeFrame.width / 60)}
                      className="overlay-point-label"
                      fontSize={Math.max(14, activeFrame.width / 28)}
                    >
                      {index === 0 ? 'A' : 'B'}
                    </text>
                  </g>
                ) : null,
              )}
            </svg>
          </div>
          {clickEnabled && (
            <div className="point-readout" data-testid="point-readout">
              <div>
                <span className="point-chip point-chip--a">A</span>
                {pointA ? `(${pointA.x_px}, ${pointA.y_px}) px` : 'click frame to place point A'}
              </div>
              <div>
                <span className="point-chip point-chip--b">B</span>
                {pointB ? `(${pointB.x_px}, ${pointB.y_px}) px` : 'click frame to place point B'}
              </div>
            </div>
          )}
        </>
      ) : (
        <div className="empty-state">Select a frame to inspect it.</div>
      )}
    </div>
  );
}
