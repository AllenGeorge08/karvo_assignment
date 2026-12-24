import { useRef, useState, type DragEvent } from 'react';
import type { RoomApi, RoomStatus } from '../api';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function looksLikeVideo(file: File): boolean {
  if (file.type.startsWith('video/')) return true;
  return /\.(mp4|mov|webm|mkv|avi|m4v)$/i.test(file.name);
}

interface UploadPanelProps {
  adapter: RoomApi;
  busy: boolean;
  demoLoaded: boolean;
  roomStatus?: RoomStatus | null;
  error: string | null;
  onLoadDemo: () => Promise<void>;
  onUpload: (file: File) => Promise<void>;
}

/**
 * Upload area. In demo mode (no backend HTTP API implemented) the UI is
 * explicit: files can be selected/dropped and inspected, but nothing is
 * uploaded or processed — the existing generated demo room is loaded instead.
 */
export function UploadPanel({
  adapter,
  busy,
  demoLoaded,
  roomStatus = null,
  error,
  onLoadDemo,
  onUpload,
}: UploadPanelProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const [processingFile, setProcessingFile] = useState(false);

  const isDemo = adapter.mode === 'demo';

  function acceptFile(next: File | null) {
    setLocalError(null);
    if (!next) {
      setFile(null);
      return;
    }
    if (!looksLikeVideo(next)) {
      setLocalError(`"${next.name}" does not look like a video file (expected MP4/WebM/MOV).`);
      setFile(null);
      return;
    }
    setFile(next);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragOver(false);
    const dropped = event.dataTransfer.files?.[0] ?? null;
    acceptFile(dropped);
  }

  async function handlePrimaryAction() {
    if (busy) return;
    if (isDemo) {
      await onLoadDemo();
      return;
    }
    if (!file) return;
    setProcessingFile(true);
    try {
      await onUpload(file);
    } finally {
      setProcessingFile(false);
    }
  }

  const selectionState = localError
    ? 'error'
    : file
      ? 'selected'
      : isDemo && demoLoaded
        ? 'idle-loaded'
        : 'idle';

  let stateText: string;
  if (isDemo) {
    stateText = busy
      ? 'Loading generated artifacts…'
      : demoLoaded
        ? 'Demo room loaded'
        : 'Waiting to load demo room';
  } else if (processingFile) {
    stateText = 'Uploading video…';
  } else if (busy) {
    switch (roomStatus) {
      case 'processing_video':
        stateText = 'Processing video…';
        break;
      case 'processing_vision':
        stateText = 'Processing vision…';
        break;
      case 'generating_scene':
        stateText = 'Generating scene…';
        break;
      case 'uploaded':
        stateText = 'Uploaded — waiting for processing…';
        break;
      default:
        stateText = 'Uploading & processing…';
    }
  } else if (roomStatus === 'awaiting_calibration') {
    stateText = 'Awaiting calibration';
  } else if (roomStatus === 'failed') {
    stateText = 'Processing failed';
  } else if (roomStatus === 'ready') {
    stateText = 'Room ready';
  } else if (file) {
    stateText = 'File selected';
  } else {
    stateText = 'No file selected';
  }

  return (
    <section className="panel upload-panel" aria-label="Video upload">
      <div className="panel-title-row">
        <span className="panel-title">Video source</span>
        <span className="muted-xs">{adapter.label}</span>
      </div>

      <div
        className={`dropzone${dragOver ? ' dropzone--over' : ''}${file ? ' dropzone--has-file' : ''}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            inputRef.current?.click();
          }
        }}
        data-testid="upload-dropzone"
      >
        <input
          ref={inputRef}
          type="file"
          accept="video/*,.mp4,.mov,.webm,.mkv,.avi"
          className="visually-hidden"
          onChange={(event) => {
            acceptFile(event.target.files?.[0] ?? null);
            event.target.value = '';
          }}
          data-testid="upload-input"
        />
        <div className="dropzone-icon" aria-hidden="true">
          ⬆
        </div>
        <div className="dropzone-text">
          {file ? file.name : 'Drop walkthrough video here or click to browse'}
        </div>
        <div className="muted-xs">
          {file
            ? `${formatBytes(file.size)} · ${file.type || 'unknown type'}`
            : 'MP4 / WebM / MOV · validation happens on the backend'}
        </div>
      </div>

      {localError && (
        <div className="inline-error" role="alert">
          {localError}
        </div>
      )}

      {file && (
        <div className="file-state">
          <span className="state-dot state-dot--selected" />
          <span>
            {isDemo
              ? 'Selected locally — not uploaded or processed in demo mode'
              : 'Selected — ready to upload'}
          </span>
          <button
            type="button"
            className="btn btn--ghost btn--small"
            onClick={() => acceptFile(null)}
          >
            Clear
          </button>
        </div>
      )}

      {isDemo && (
        <div className="notice notice--info" data-testid="demo-upload-notice">
          <strong>Demo mode.</strong> The FastAPI backend is not connected. No video is uploaded or
          processed here; the button loads the existing generated <code>demo-room</code> artifacts
          synced from backend storage.
        </div>
      )}

      <div className="upload-actions">
        {isDemo ? (
          <button
            type="button"
            className="btn btn--primary"
            onClick={handlePrimaryAction}
            disabled={busy}
            data-testid="load-demo-button"
          >
            {busy ? 'Loading demo artifacts…' : demoLoaded ? 'Reload demo room' : 'Load demo room'}
          </button>
        ) : (
          <button
            type="button"
            className="btn btn--primary"
            onClick={handlePrimaryAction}
            disabled={!file || busy || processingFile}
            data-testid="upload-process-button"
          >
            {busy || processingFile ? 'Processing…' : 'Upload & process'}
          </button>
        )}
      </div>

      <div className="upload-state-line" data-testid="upload-state" data-state={selectionState}>
        {stateText}
      </div>

      {error && (
        <div className="inline-error" role="alert">
          {error}
        </div>
      )}
    </section>
  );
}
