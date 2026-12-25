import type { RoomDetail, StageState, WarningMessage } from '../api/types';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatDuration(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds - mins * 60;
  return mins > 0 ? `${mins}m ${secs.toFixed(1)}s` : `${secs.toFixed(1)}s`;
}

const STAGE_LABELS: Record<StageState['stage'], string> = {
  video: 'Video processing',
  vision: 'Visual reconstruction',
  reconstruction: 'Sparse reconstruction (SfM)',
  estimation: 'Reference estimate',
  calibration: 'Calibration',
  scene: 'Scene & GLB export',
};

function StageRow({ stage }: { stage: StageState }) {
  return (
    <li className={`stage-row stage-row--${stage.status}`}>
      <div className="stage-head">
        <span className={`stage-status-dot stage-status-dot--${stage.status}`} />
        <span className="stage-name">{STAGE_LABELS[stage.stage] ?? stage.stage}</span>
        <span className={`stage-badge stage-badge--${stage.status}`}>{stage.status}</span>
      </div>
      {stage.message && <div className="stage-message">{stage.message}</div>}
      {stage.error && (
        <div className="inline-error inline-error--small">
          {stage.error.code}: {stage.error.message}
        </div>
      )}
      {stage.warnings.length > 0 && (
        <ul className="stage-warnings">
          {stage.warnings.map((warning, index) => (
            <li key={`${warning.code}-${index}`}>
              <code>{warning.code}</code> {warning.message}
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}

function WarningsBlock({ warnings }: { warnings: WarningMessage[] }) {
  if (warnings.length === 0) return null;
  return (
    <div className="warnings-block">
      <div className="panel-subtitle">Warnings ({warnings.length})</div>
      <ul className="warning-list">
        {warnings.map((warning, index) => (
          <li key={`${warning.code}-${index}`}>
            <div>
              <code>{warning.code}</code>
              {warning.stage ? <span className="muted-xs"> · {warning.stage}</span> : null}
            </div>
            <div>{warning.message}</div>
          </li>
        ))}
      </ul>
    </div>
  );
}

interface PipelinePanelProps {
  room: RoomDetail | null;
  loading: boolean;
  adapterLabel: string;
  mode?: 'demo' | 'live';
}

export function PipelinePanel({
  room,
  loading,
  adapterLabel,
  mode = 'demo',
}: PipelinePanelProps) {
  if (loading && !room) {
    return (
      <section className="panel" aria-label="Processing pipeline">
        <div className="panel-title">Processing pipeline</div>
        <div className="loading-line">
          <span className="spinner" />{' '}
          {mode === 'live' ? 'Waiting for backend processing state…' : 'Loading synced demo artifacts…'}
        </div>
        <div className="muted-xs">{adapterLabel}</div>
      </section>
    );
  }

  if (!room) {
    return (
      <section className="panel" aria-label="Processing pipeline">
        <div className="panel-title">Processing pipeline</div>
        <div className="empty-state">No room loaded.</div>
      </section>
    );
  }

  const video = room.video;
  const scene = room.scene;

  return (
    <>
      <section className="panel" aria-label="Processing pipeline">
        <div className="panel-title-row">
          <span className="panel-title">Processing pipeline</span>
          <span className={`status-pill status-pill--${room.status}`}>{room.status}</span>
        </div>
        <div className="muted-xs pipeline-meta">
          Room <code>{room.room_id}</code> · updated {new Date(room.updated_at).toLocaleString()}
        </div>
        <ol className="stage-list">
          {room.stages.map((stage) => (
            <StageRow key={stage.stage} stage={stage} />
          ))}
        </ol>
        {room.error && (
          <div className="inline-error" role="alert">
            {room.error.code}: {room.error.message}
          </div>
        )}
        <WarningsBlock warnings={room.warnings} />
      </section>

      {video && (
        <section className="panel" aria-label="Source video metadata">
          <div className="panel-title-row">
            <span className="panel-title">Source video</span>
            <span className="muted-xs">
              {room.video_processing
                ? `${room.video_processing.extracted_frames.length} frames · ${room.video_processing.selected_frames.length} keyframes`
                : ''}
            </span>
          </div>
          <dl className="kv-list">
            <div>
              <dt>Filename</dt>
              <dd title={video.filename}>{video.filename}</dd>
            </div>
            <div>
              <dt>Duration</dt>
              <dd>{formatDuration(video.duration_s)}</dd>
            </div>
            <div>
              <dt>Resolution</dt>
              <dd>
                {video.width}×{video.height} @ {video.fps} fps
              </dd>
            </div>
            <div>
              <dt>Size</dt>
              <dd>{formatBytes(video.size_bytes)}</dd>
            </div>
            <div>
              <dt>Codec</dt>
              <dd>{video.codec ?? 'unknown'}</dd>
            </div>
          </dl>
          {room.video_processing && room.video_processing.selected_frames.length > 0 && (
            <div className="muted-xs">
              Timestamps preserved from extracted frames. Selected keyframes are highlighted in the
              Frames tab.
            </div>
          )}
        </section>
      )}

      {scene && (
        <section className="panel" aria-label="Generated scene metadata">
          <div className="panel-title-row">
            <span className="panel-title">Scene artifact</span>
            <span className="muted-xs">{scene.glb.relative_path}</span>
          </div>
          <dl className="kv-list">
            <div>
              <dt>GLB size</dt>
              <dd>{formatBytes(scene.glb_size_bytes)}</dd>
            </div>
            <div>
              <dt>Generated</dt>
              <dd>{new Date(scene.generated_at).toLocaleString()}</dd>
            </div>
            <div>
              <dt>Textures</dt>
              <dd>
                {Object.keys(scene.wall_textures ?? {}).length === 0
                  ? 'None mapped — neutral fallback materials in GLB'
                  : `${Object.keys(scene.wall_textures).length} mapped`}
              </dd>
            </div>
            <div>
              <dt>Reference</dt>
              <dd>{scene.reference_measurement ? `${scene.reference_measurement.value_m} m` : 'None'}</dd>
            </div>
          </dl>
        </section>
      )}
    </>
  );
}
