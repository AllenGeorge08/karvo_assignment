import { useState } from 'react';
import type { RoomStatus } from '../api/types';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

const STATUS_LABELS: Record<RoomStatus, string> = {
  uploaded: 'Uploaded',
  processing_video: 'Processing video',
  processing_vision: 'Processing vision',
  awaiting_calibration: 'Awaiting calibration',
  generating_scene: 'Generating scene',
  ready: 'Ready',
  failed: 'Failed',
};

function DownloadGlbButton({
  url,
  expectedSize,
}: {
  url: string;
  expectedSize?: number;
}) {
  const [state, setState] = useState<'idle' | 'preparing' | 'error' | 'done'>('idle');
  const [message, setMessage] = useState<string | null>(null);

  async function handleDownload() {
    setState('preparing');
    setMessage(null);
    try {
      const response = await fetch(url, { cache: 'no-store' });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status} while fetching ${url}`);
      }
      const blob = await response.blob();
      if (blob.size === 0) throw new Error('Downloaded GLB is empty');
      const header = new Uint8Array(await blob.slice(0, 4).arrayBuffer());
      const magic = String.fromCharCode(header[0], header[1], header[2], header[3]);
      if (magic !== 'glTF') {
        throw new Error('Downloaded file does not have a binary glTF (glTF) header');
      }
      const objectUrl = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = objectUrl;
      anchor.download = 'room.glb';
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 2000);
      setState('done');
      const sizeNote =
        expectedSize !== undefined && expectedSize !== blob.size
          ? ` (scene metadata reported ${formatBytes(expectedSize)})`
          : '';
      setMessage(`Downloaded room.glb — ${formatBytes(blob.size)}${sizeNote}`);
    } catch (error) {
      setState('error');
      setMessage(error instanceof Error ? error.message : 'GLB download failed');
    }
  }

  return (
    <div className="download-wrap">
      <button
        type="button"
        className="btn btn--primary"
        onClick={handleDownload}
        disabled={state === 'preparing'}
        data-testid="download-glb"
      >
        {state === 'preparing' ? 'Preparing GLB…' : 'Download GLB'}
      </button>
      {message && (
        <span
          className={state === 'error' ? 'download-msg download-msg--error' : 'download-msg'}
          role={state === 'error' ? 'alert' : 'status'}
        >
          {message}
        </span>
      )}
    </div>
  );
}

interface HeaderProps {
  adapterLabel: string;
  mode: 'demo' | 'live';
  roomId: string | null;
  status: RoomStatus | null;
  glbUrl: string | null;
  glbSizeBytes?: number;
}

export function Header({ adapterLabel, mode, roomId, status, glbUrl, glbSizeBytes }: HeaderProps) {
  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-mark" aria-hidden="true">
          RV
        </div>
        <div>
          <div className="brand-name">RoomVision</div>
          <div className="brand-sub">Rectangular room reconstruction</div>
        </div>
      </div>

      <div className="topbar-status">
        <span
          className={`mode-chip ${mode === 'demo' ? 'mode-chip--demo' : 'mode-chip--live'}`}
          title={adapterLabel}
          data-testid="adapter-mode"
        >
          {mode === 'demo' ? 'DEMO ASSETS' : 'LIVE API'}
        </span>
        {roomId && (
          <span className="topbar-meta">
            room <code>{roomId}</code>
          </span>
        )}
        {status && (
          <span className={`status-pill status-pill--${status}`} data-testid="room-status">
            {STATUS_LABELS[status]}
          </span>
        )}
      </div>

      <div className="topbar-actions">
        {glbUrl ? (
          <DownloadGlbButton url={glbUrl} expectedSize={glbSizeBytes} />
        ) : (
          <span className="muted-xs">No GLB available</span>
        )}
      </div>
    </header>
  );
}
