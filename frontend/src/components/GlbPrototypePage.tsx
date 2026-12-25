import {
  useCallback,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
} from 'react';
import type { SceneBounds } from '../lib/scene';
import { ViewerPanel } from './ViewerPanel';

const SAMPLE_URL = '/scene.glb';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/**
 * Standalone prototype page: load any local .glb (or URL) and render it with
 * the existing RoomVision ViewerPanel. No backend upload or schema changes.
 */
export function GlbPrototypePage() {
  const [glbUrl, setGlbUrl] = useState<string | null>(SAMPLE_URL);
  const [glbBuffer, setGlbBuffer] = useState<ArrayBuffer | null>(null);
  const [sourceName, setSourceName] = useState(SAMPLE_URL);
  const [fileSize, setFileSize] = useState<number | undefined>(undefined);
  const [urlInput, setUrlInput] = useState(SAMPLE_URL);
  const [bounds, setBounds] = useState<SceneBounds | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const loadRequestRef = useRef(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadFile = useCallback(async (file: File) => {
    if (!file.name.toLowerCase().endsWith('.glb')) {
      setError(`Unsupported file "${file.name}". Please choose a .glb file.`);
      return;
    }
    if (file.size === 0) {
      setError(`File "${file.name}" is empty.`);
      return;
    }
    const requestId = ++loadRequestRef.current;
    try {
      const buffer = await file.arrayBuffer();
      if (loadRequestRef.current !== requestId) return;
      // Read the file directly and let GLTFLoader parse the ArrayBuffer. This
      // avoids relying on fetch(blob:...) support for local uploads.
      setGlbBuffer(buffer);
      setGlbUrl(file.name);
      setSourceName(file.name);
      setFileSize(file.size);
      setBounds(null);
      setError(null);
    } catch {
      if (loadRequestRef.current !== requestId) return;
      setError(`Could not read "${file.name}".`);
    }
  }, []);

  const loadUrl = useCallback((raw: string) => {
    const url = raw.trim();
    if (!url) {
      setError('Enter a GLB URL or choose a local .glb file.');
      return;
    }
    loadRequestRef.current += 1;
    setGlbBuffer(null);
    setGlbUrl(url);
    setSourceName(url);
    setFileSize(undefined);
    setBounds(null);
    setError(null);
  }, []);

  const handleSample = useCallback(() => {
    loadRequestRef.current += 1;
    setUrlInput(SAMPLE_URL);
    setGlbBuffer(null);
    setGlbUrl(SAMPLE_URL);
    setSourceName(SAMPLE_URL);
    setFileSize(undefined);
    setBounds(null);
    setError(null);
  }, []);

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) void loadFile(file);
    event.target.value = '';
  };

  const handleUrlSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    loadUrl(urlInput);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) void loadFile(file);
  };

  const handleBoundsMeasured = useCallback((next: SceneBounds | null) => {
    setBounds(next);
  }, []);

  return (
    <div
      style={{
        height: '100vh',
        display: 'flex',
        flexDirection: 'column',
        background: 'var(--bg)',
        color: 'var(--text)',
      }}
    >
      <header
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 12,
          flexWrap: 'wrap',
          padding: '12px 16px',
          borderBottom: '1px solid var(--border)',
          background: 'rgba(9, 14, 20, 0.92)',
        }}
      >
        <div>
          <div style={{ fontWeight: 600, fontSize: 14, color: 'var(--text-strong)' }}>
            GLB Prototype
          </div>
          <div style={{ color: 'var(--muted)', fontSize: 12 }}>
            Load a .glb directly and inspect it with the RoomVision viewer.
          </div>
        </div>
        <div style={{ flex: 1 }} />
        <button type="button" className="btn btn--ghost btn--small" onClick={handleSample}>
          Load sample scene.glb
        </button>
      </header>

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 12,
          flexWrap: 'wrap',
          padding: '10px 16px',
          borderBottom: '1px solid var(--border)',
          background: 'var(--panel-2)',
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".glb,model/gltf-binary"
          onChange={handleFileChange}
          style={{ display: 'none' }}
        />
        <button
          type="button"
          className="btn"
          onClick={() => fileInputRef.current?.click()}
        >
          Choose .glb
        </button>
        <form
          onSubmit={handleUrlSubmit}
          style={{ display: 'flex', gap: 8, flex: 1, minWidth: 280 }}
        >
          <input
            type="text"
            value={urlInput}
            onChange={(event) => setUrlInput(event.target.value)}
            placeholder="/scene.glb or https://.../model.glb"
            aria-label="GLB URL"
            style={{
              flex: 1,
              minWidth: 0,
              padding: '7px 10px',
              borderRadius: 6,
              border: '1px solid var(--border)',
              background: 'var(--panel)',
              color: 'var(--text)',
            }}
          />
          <button type="submit" className="btn btn--ghost">
            Load URL
          </button>
        </form>
      </div>

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 16,
          flexWrap: 'wrap',
          padding: '7px 16px',
          borderBottom: '1px solid var(--border-soft)',
          color: 'var(--muted)',
          fontSize: 12,
        }}
      >
        <span
          style={{
            maxWidth: 420,
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            whiteSpace: 'nowrap',
          }}
          title={sourceName}
        >
          Source: <strong style={{ color: 'var(--text)' }}>{sourceName}</strong>
        </span>
        {fileSize !== undefined && <span>Size: {formatBytes(fileSize)}</span>}
        {bounds && (
          <span>
            Bounds: {bounds.widthM.toFixed(2)} × {bounds.lengthM.toFixed(2)} ×{' '}
            {bounds.heightM.toFixed(2)} m
          </span>
        )}
      </div>

      {error && (
        <div
          role="alert"
          style={{
            padding: '8px 16px',
            borderBottom: '1px solid var(--border)',
            background: 'rgba(248, 113, 113, 0.12)',
            color: 'var(--red)',
            fontSize: 12,
          }}
        >
          {error}
        </div>
      )}

      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        style={{
          flex: 1,
          minHeight: 0,
          display: 'flex',
          flexDirection: 'column',
          position: 'relative',
          outline: dragging ? '2px dashed var(--accent)' : 'none',
          outlineOffset: -4,
        }}
      >
        <ViewerPanel
          glbUrl={glbUrl}
          glbBuffer={glbBuffer}
          sceneDimensions={null}
          glbSizeBytes={fileSize}
          onBoundsMeasured={handleBoundsMeasured}
        />
        {dragging && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              background: 'rgba(7, 11, 16, 0.72)',
              color: 'var(--text-strong)',
              fontSize: 16,
              fontWeight: 600,
              pointerEvents: 'none',
            }}
          >
            Drop .glb to load
          </div>
        )}
      </div>
    </div>
  );
}
