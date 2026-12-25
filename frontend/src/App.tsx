import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  createRoomAdapter,
  type CalibrationRequest,
  type EstimatedRoomDimensions,
  type ReferenceCalibration,
  type RoomDetail,
} from './api';
import { CalibrationPanel, type EstimateDraftSeed } from './components/CalibrationPanel';
import { DimensionStrip } from './components/DimensionStrip';
import { FloorPlan } from './components/FloorPlan';
import { Header } from './components/Header';
import { PanoramaPanel } from './components/PanoramaPanel';
import { PipelinePanel } from './components/PipelinePanel';
import { ReferenceCalibrationPanel } from './components/ReferenceCalibrationPanel';
import { UploadPanel } from './components/UploadPanel';
import { ViewerPanel } from './components/ViewerPanel';
import type { SceneBounds } from './lib/scene';
import type { DimensionDraftPreview } from './lib/calibration';

type TabId = 'calibrate' | 'frames' | 'panorama';

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export default function App() {
  const adapter = useMemo(() => createRoomAdapter(), []);
  const [room, setRoom] = useState<RoomDetail | null>(null);
  const [loading, setLoading] = useState<boolean>(adapter.mode === 'demo');
  const [error, setError] = useState<string | null>(null);
  const [glbBounds, setGlbBounds] = useState<SceneBounds | null>(null);
  const [draftPreview, setDraftPreview] = useState<DimensionDraftPreview | null>(null);
  const [estimateSeed, setEstimateSeed] = useState<EstimateDraftSeed | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>('calibrate');
  const pollTimer = useRef<number | null>(null);
  const estimateNonce = useRef(0);

  const stopPolling = useCallback(() => {
    if (pollTimer.current !== null) {
      window.clearTimeout(pollTimer.current);
      pollTimer.current = null;
    }
  }, []);

  useEffect(() => stopPolling, [stopPolling]);

  const loadDemoRoom = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const detail = await adapter.loadInitialRoom();
      if (!detail) {
        setError('The adapter returned no room to display.');
        return;
      }
      setRoom(detail);
      setGlbBounds(null);
      setDraftPreview(null);
      setEstimateSeed(null);
    } catch (err) {
      setError(
        `Could not load synced demo artifacts. Run "npm run sync-demo" to copy the generated demo-room outputs from backend storage. (${errorMessage(err)})`,
      );
    } finally {
      setLoading(false);
    }
  }, [adapter]);

  useEffect(() => {
    if (adapter.mode === 'demo') {
      void loadDemoRoom();
    } else {
      setLoading(false);
    }
  }, [adapter, loadDemoRoom]);

  const handleUpload = useCallback(
    async (file: File) => {
      stopPolling();
      setLoading(true);
      setError(null);
      try {
        const detail = await adapter.uploadVideo(file);
        setRoom(detail);
        setGlbBounds(null);
        setDraftPreview(null);
        setEstimateSeed(null);
        const terminal = new Set(['ready', 'awaiting_calibration', 'failed']);
        if (terminal.has(detail.status)) {
          setLoading(false);
          return;
        }
        // Poll the documented GET /api/rooms/{room_id} endpoint; all progress
        // shown comes from backend state, never fabricated locally.
        let attempts = 0;
        const poll = async () => {
          attempts += 1;
          try {
            const next = await adapter.getRoom(detail.room_id);
            setRoom(next);
            if (next.status === 'failed') {
              setError(
                next.error
                  ? `${next.error.code}: ${next.error.message}`
                  : next.stages.find((stage) => stage.error)?.error?.message ?? 'Room processing failed.',
              );
            }
            if (terminal.has(next.status) || attempts >= 150) {
              setLoading(false);
              return;
            }
          } catch (err) {
            setError(errorMessage(err));
            setLoading(false);
            return;
          }
          pollTimer.current = window.setTimeout(() => {
            void poll();
          }, 2000);
        };
        pollTimer.current = window.setTimeout(() => {
          void poll();
        }, 1500);
      } catch (err) {
        setError(errorMessage(err));
        setLoading(false);
      }
    },
    [adapter, stopPolling],
  );

  const handleApplyCalibration = useCallback(
    async (request: CalibrationRequest) => {
      if (!room) {
        throw new Error('No room is loaded; upload a video before saving calibration.');
      }
      const roomId = room.room_id;
      stopPolling();
      setError(null);
      try {
        const calibrated = await adapter.putCalibration(roomId, request);
        setRoom(calibrated);
        setGlbBounds(null);
        setDraftPreview(null);
        setEstimateSeed(null);
        const ready = await adapter.generateScene(roomId);
        setRoom(ready);
        setGlbBounds(null);
        setDraftPreview(null);
        setEstimateSeed(null);
      } catch (err) {
        // Refresh so a backend failed status/error is displayed honestly.
        try {
          const refreshed = await adapter.getRoom(roomId);
          setRoom(refreshed);
        } catch {
          // Keep the original error if the room cannot be refreshed.
        }
        const message = errorMessage(err);
        setError(message);
        throw err;
      }
    },
    [adapter, room, stopPolling],
  );

  const handleSubmitReferenceCalibration = useCallback(
    async (request: ReferenceCalibration) => {
      if (!room) {
        throw new Error('No room is loaded; upload a video before saving a reference calibration.');
      }
      const roomId = room.room_id;
      setError(null);
      try {
        // A 200 response can still carry room_estimation.available=false; that
        // is a valid backend outcome surfaced in the panel, not an HTTP error.
        const updated = await adapter.putReferenceCalibration(roomId, request);
        setRoom(updated);
      } catch (err) {
        try {
          const refreshed = await adapter.getRoom(roomId);
          setRoom(refreshed);
        } catch {
          // Keep the original error if the room cannot be refreshed.
        }
        const message = errorMessage(err);
        setError(message);
        throw err;
      }
    },
    [adapter, room],
  );

  const handleUseEstimateInCalibration = useCallback(
    (dimensions: EstimatedRoomDimensions) => {
      estimateNonce.current += 1;
      setEstimateSeed({ dimensions, nonce: estimateNonce.current });
      setActiveTab('calibrate');
    },
    [],
  );

  const handleEstimateSeedApplied = useCallback((nonce: number) => {
    setEstimateSeed((previous) => (previous && previous.nonce === nonce ? null : previous));
  }, []);

  const handleBoundsMeasured = useCallback((bounds: SceneBounds | null) => {
    setGlbBounds(bounds);
  }, []);

  const scene = room?.scene ?? null;
  const glbUrl = scene ? adapter.getGlbUrl(scene) : null;
  const frames = room?.video_processing?.extracted_frames ?? [];
  const selectedFrameIds = useMemo(
    () => new Set((room?.video_processing?.selected_frames ?? []).map((frame) => frame.frame_id)),
    [room],
  );

  return (
    <div className="app">
      <Header
        adapterLabel={adapter.label}
        mode={adapter.mode}
        roomId={room?.room_id ?? null}
        status={room?.status ?? null}
        glbUrl={glbUrl}
        glbSizeBytes={scene?.glb_size_bytes}
      />

      {error && (
        <div className="global-error" role="alert">
          <span>{error}</span>
          <button type="button" className="btn btn--ghost btn--small" onClick={() => setError(null)}>
            Dismiss
          </button>
        </div>
      )}

      <div className="workspace">
        <aside className="sidebar sidebar--left" aria-label="Source and pipeline">
          <UploadPanel
            adapter={adapter}
            busy={loading}
            demoLoaded={adapter.mode === 'demo' && room !== null}
            roomStatus={room?.status ?? null}
            error={null}
            onLoadDemo={loadDemoRoom}
            onUpload={handleUpload}
          />
          <PipelinePanel
            room={room}
            loading={loading}
            adapterLabel={adapter.label}
            mode={adapter.mode}
          />
        </aside>

        <main className="main">
          <ViewerPanel
            glbUrl={glbUrl}
            sceneDimensions={scene?.dimensions ?? null}
            glbSizeBytes={scene?.glb_size_bytes}
            draftPreview={draftPreview}
            onBoundsMeasured={handleBoundsMeasured}
          />
          <div className="lower-grid">
            <DimensionStrip
              sceneDimensions={scene?.dimensions ?? null}
              bounds={glbBounds}
              draftPreview={draftPreview}
            />
            <FloorPlan
              bounds={glbBounds}
              sceneDimensions={scene?.dimensions ?? null}
              draftPreview={draftPreview}
            />
          </div>
        </main>

        <aside className="sidebar sidebar--right" aria-label="Calibration and inspection">
          <div className="tabs" role="tablist" aria-label="Room inspection panels">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'calibrate'}
              className={`tab${activeTab === 'calibrate' ? ' tab--active' : ''}`}
              onClick={() => setActiveTab('calibrate')}
              data-testid="tab-calibrate"
            >
              Calibrate
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'frames'}
              className={`tab${activeTab === 'frames' ? ' tab--active' : ''}`}
              onClick={() => setActiveTab('frames')}
              data-testid="tab-frames"
            >
              Frames & reference
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'panorama'}
              className={`tab${activeTab === 'panorama' ? ' tab--active' : ''}`}
              onClick={() => setActiveTab('panorama')}
              data-testid="tab-panorama"
            >
              Panorama
            </button>
          </div>
          <div className="tab-panel panel" role="tabpanel">
            {activeTab === 'calibrate' && (
              <CalibrationPanel
                room={room}
                scene={scene}
                mode={adapter.mode}
                onDraftPreviewChange={setDraftPreview}
                onApplyCalibration={handleApplyCalibration}
                estimateToApply={estimateSeed}
                onEstimateSeedApplied={handleEstimateSeedApplied}
              />
            )}
            {activeTab === 'frames' &&
              (frames.length > 0 ? (
                <ReferenceCalibrationPanel
                  frames={frames}
                  selectedFrameIds={selectedFrameIds}
                  room={room}
                  mode={adapter.mode}
                  onSubmitReferenceCalibration={handleSubmitReferenceCalibration}
                  onUseEstimateInCalibration={handleUseEstimateInCalibration}
                />
              ) : (
                <div className="empty-state">
                  {loading ? 'Loading frames…' : 'No extracted frames available.'}
                </div>
              ))}
            {activeTab === 'panorama' && (
              <PanoramaPanel visualAssets={room?.visual_assets ?? null} />
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
