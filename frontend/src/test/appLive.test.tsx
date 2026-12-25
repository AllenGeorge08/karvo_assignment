import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { RoomDetail } from '../api/types';

vi.mock('../components/ViewerPanel', () => ({
  ViewerPanel: ({ glbUrl }: { glbUrl: string | null }) => (
    <div data-testid="viewer-mock" data-glb-url={glbUrl ?? ''}>
      3D viewer (mocked in jsdom)
    </div>
  ),
}));

import App from '../App';

function makeDimensions() {
  return {
    width: { value_m: 3.048, source: 'user_measured' as const, note: null },
    length: { value_m: 6.096, source: 'user_measured' as const, note: null },
    height: { value_m: 2.4384, source: 'user_measured' as const, note: null },
  };
}

function awaitingRoom(roomId: string): RoomDetail {
  return {
    room_id: roomId,
    status: 'awaiting_calibration',
    stages: [
      { stage: 'video', status: 'completed', message: '1 frame', warnings: [] },
      { stage: 'vision', status: 'completed', message: '1 panorama', warnings: [] },
      { stage: 'calibration', status: 'pending', message: null, warnings: [] },
      { stage: 'scene', status: 'pending', message: null, warnings: [] },
    ],
    warnings: [],
    error: null,
    updated_at: '2026-12-24T12:00:01Z',
    created_at: '2026-12-24T12:00:00Z',
    video_processing: {
      room_id: roomId,
      video: {
        filename: 'tour.mp4',
        content_type: 'video/mp4',
        size_bytes: 2048,
        duration_s: 5,
        width: 640,
        height: 360,
        fps: 30,
        codec: 'h264',
      },
      extracted_frames: [
        {
          frame_id: 'frame_0001',
          timestamp_s: 0.5,
          image: {
            relative_path: 'frames/frame_0001.jpg',
            url: `/api/rooms/${roomId}/assets/frames/frame_0001.jpg`,
          },
          width: 640,
          height: 360,
          blur_score: 40,
        },
      ],
      selected_frames: [],
      warnings: [],
    },
    visual_assets: {
      room_id: roomId,
      available: true,
      panoramas: [
        {
          panorama_id: 'panorama_0001',
          image: {
            relative_path: 'vision/panorama_0001.jpg',
            url: `/api/rooms/${roomId}/assets/vision/panorama_0001.jpg`,
          },
          width: 1024,
          height: 512,
          source_frame_ids: ['frame_0001'],
        },
      ],
      wall_candidates: [],
      warnings: [],
    },
    calibration: null,
    scene: null,
  };
}

function processingRoom(roomId: string): RoomDetail {
  return {
    room_id: roomId,
    status: 'processing_video',
    stages: [
      { stage: 'video', status: 'processing', message: 'Queued', warnings: [] },
      { stage: 'vision', status: 'pending', message: null, warnings: [] },
      { stage: 'calibration', status: 'pending', message: null, warnings: [] },
      { stage: 'scene', status: 'pending', message: null, warnings: [] },
    ],
    warnings: [],
    error: null,
    updated_at: '2026-12-24T12:00:00Z',
    created_at: '2026-12-24T12:00:00Z',
    calibration: null,
    scene: null,
  };
}

function readyRoom(roomId: string): RoomDetail {
  const base = awaitingRoom(roomId);
  return {
    ...base,
    status: 'ready',
    updated_at: '2026-12-24T12:00:03Z',
    calibration: { dimensions: makeDimensions(), reference_measurement: null },
    scene: {
      room_id: roomId,
      dimensions: makeDimensions(),
      reference_measurement: null,
      wall_textures: {},
      glb: { relative_path: 'scene/room.glb', url: `/api/rooms/${roomId}/glb` },
      glb_size_bytes: 4096,
      generated_at: '2026-12-24T12:00:03Z',
      warnings: [],
    },
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('App live flow', () => {
  beforeEach(() => {
    vi.stubEnv('VITE_USE_DEMO', 'false');
    vi.stubEnv('VITE_API_BASE_URL', '');
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
  });

  it('uploads, polls to awaiting_calibration, saves calibration and loads the live GLB', async () => {
    const roomId = 'room-live-1';
    const calls: Array<{ url: string; method: string; body?: unknown }> = [];
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      const method = init?.method ?? 'GET';
      calls.push({ url, method, body: init?.body });
      if (url === '/api/rooms' && method === 'POST') {
        return jsonResponse(processingRoom(roomId), 201);
      }
      if (url === `/api/rooms/${roomId}` && method === 'GET') {
        return jsonResponse(awaitingRoom(roomId));
      }
      if (url === `/api/rooms/${roomId}/calibration` && method === 'PUT') {
        const calibrated = awaitingRoom(roomId);
        return jsonResponse({
          ...calibrated,
          calibration: JSON.parse(String(init?.body)),
        });
      }
      if (url === `/api/rooms/${roomId}/scene` && method === 'POST') {
        return jsonResponse(readyRoom(roomId));
      }
      return jsonResponse({ error: { code: 'ROOM_NOT_FOUND', message: 'missing' } }, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    expect(screen.getByTestId('adapter-mode')).toHaveTextContent('LIVE API');
    expect(screen.queryByTestId('demo-upload-notice')).not.toBeInTheDocument();

    const file = new File(['video-bytes'], 'tour.mp4', { type: 'video/mp4' });
    fireEvent.change(screen.getByTestId('upload-input'), { target: { files: [file] } });
    fireEvent.click(screen.getByTestId('upload-process-button'));

    await waitFor(
      () => expect(screen.getByTestId('room-status')).toHaveTextContent('Processing video'),
      { timeout: 2000 },
    );
    expect(screen.getByTestId('upload-state')).toHaveTextContent('Processing video…');

    await waitFor(
      () => expect(screen.getByTestId('room-status')).toHaveTextContent('Awaiting calibration'),
      { timeout: 4000 },
    );
    expect(screen.getByTestId('upload-state')).toHaveTextContent('Awaiting calibration');

    // Asset URLs from the live backend are API-relative and used as returned.
    fireEvent.click(screen.getByTestId('tab-frames'));
    const frameImage = await screen.findByAltText('Extracted frame frame_0001');
    expect(frameImage).toHaveAttribute(
      'src',
      `/api/rooms/${roomId}/assets/frames/frame_0001.jpg`,
    );

    fireEvent.click(screen.getByTestId('tab-calibrate'));
    fireEvent.change(screen.getByTestId('draft-width'), { target: { value: '10' } });
    fireEvent.change(screen.getByTestId('draft-length'), { target: { value: '20' } });
    fireEvent.change(screen.getByTestId('draft-height'), { target: { value: '8' } });
    fireEvent.click(screen.getByTestId('apply-calibration'));

    await waitFor(
      () => expect(screen.getByTestId('room-status')).toHaveTextContent('Ready'),
      { timeout: 2000 },
    );
    expect(screen.getByTestId('viewer-mock')).toHaveAttribute(
      'data-glb-url',
      `/api/rooms/${roomId}/glb`,
    );
    expect(screen.queryByTestId('demo-upload-notice')).not.toBeInTheDocument();
    expect(screen.getByTestId('upload-state')).toHaveTextContent('Room ready');
    expect(screen.getByTestId('download-glb')).toBeInTheDocument();

    const putCall = calls.find((call) => call.method === 'PUT');
    expect(putCall?.url).toBe(`/api/rooms/${roomId}/calibration`);
    const payload = JSON.parse(String(putCall?.body));
    expect(payload.dimensions.width.value_m).toBeCloseTo(3.048, 6);
    expect(payload.dimensions.length.value_m).toBeCloseTo(6.096, 6);
    expect(payload.dimensions.height.value_m).toBeCloseTo(2.4384, 6);
    expect(payload.dimensions.width.source).toBe('user_corrected');

    const postScene = calls.find(
      (call) => call.method === 'POST' && call.url === `/api/rooms/${roomId}/scene`,
    );
    expect(postScene).toBeDefined();
  });

  it('shows backend scene-generation errors and refreshes the failed room state', async () => {
    const roomId = 'room-err-1';
    let sceneAttempts = 0;
    let refreshAfterFailure = false;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      const method = init?.method ?? 'GET';
      if (url === '/api/rooms' && method === 'POST') {
        return jsonResponse(awaitingRoom(roomId), 201);
      }
      if (url === `/api/rooms/${roomId}/calibration` && method === 'PUT') {
        return jsonResponse({
          ...awaitingRoom(roomId),
          calibration: JSON.parse(String(init?.body)),
        });
      }
      if (url === `/api/rooms/${roomId}/scene` && method === 'POST') {
        sceneAttempts += 1;
        return jsonResponse(
          {
            error: {
              code: 'SCENE_GENERATION_FAILED',
              message: 'Mesh export failed on backend',
            },
          },
          500,
        );
      }
      if (url === `/api/rooms/${roomId}` && method === 'GET') {
        if (sceneAttempts > 0) refreshAfterFailure = true;
        return jsonResponse({
          ...awaitingRoom(roomId),
          status: 'failed',
          error: { code: 'SCENE_GENERATION_FAILED', message: 'Mesh export failed on backend' },
        });
      }
      return jsonResponse({ error: { code: 'ROOM_NOT_FOUND', message: 'missing' } }, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    const file = new File(['video-bytes'], 'tour.mp4', { type: 'video/mp4' });
    fireEvent.change(screen.getByTestId('upload-input'), { target: { files: [file] } });
    fireEvent.click(screen.getByTestId('upload-process-button'));

    await waitFor(
      () => expect(screen.getByTestId('room-status')).toHaveTextContent('Awaiting calibration'),
      { timeout: 2000 },
    );

    fireEvent.change(screen.getByTestId('draft-width'), { target: { value: '10' } });
    fireEvent.change(screen.getByTestId('draft-length'), { target: { value: '20' } });
    fireEvent.change(screen.getByTestId('draft-height'), { target: { value: '8' } });
    fireEvent.click(screen.getByTestId('apply-calibration'));

    expect(await screen.findByTestId('calibration-apply-error')).toHaveTextContent(
      'Mesh export failed on backend',
    );
    await waitFor(
      () => expect(screen.getByTestId('room-status')).toHaveTextContent('Failed'),
      { timeout: 2000 },
    );
    expect(refreshAfterFailure).toBe(true);
    expect(screen.getByTestId('viewer-mock')).toHaveAttribute('data-glb-url', '');
  });

  it('saves a reference, shows the unverified estimate, and applies it only after user confirmation', async () => {
    const roomId = 'room-ref-1';
    const reference = {
      frame_id: 'frame_0001',
      point_a: { x_px: 100, y_px: 100 },
      point_b: { x_px: 200, y_px: 100 },
      known_length_m: 0.9144,
      source: 'user_measured',
      label: 'Reference distance',
    };
    const estimateDims = {
      width: { value_m: 3.048, source: 'vision_estimated' as const, uncertainty_m: 0.15, verified: false as const },
      length: { value_m: 6.096, source: 'vision_estimated' as const, uncertainty_m: 0.3, verified: false as const },
      height: { value_m: 2.4384, source: 'vision_estimated' as const, uncertainty_m: 0.08, verified: false as const },
    };
    let calibrationBody: unknown = null;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      const method = init?.method ?? 'GET';
      if (url === '/api/rooms' && method === 'POST') {
        return jsonResponse(awaitingRoom(roomId), 201);
      }
      if (url === `/api/rooms/${roomId}` && method === 'GET') {
        return jsonResponse(awaitingRoom(roomId));
      }
      if (url === `/api/rooms/${roomId}/reference-calibration` && method === 'PUT') {
        return jsonResponse({
          ...awaitingRoom(roomId),
          reference_calibration: reference,
          sparse_reconstruction: {
            room_id: roomId,
            available: true,
            registered_frame_ids: ['frame_0001'],
            metrics: {
              registered_frames: 1,
              point_count: 12,
              observation_count: 24,
              mean_reprojection_error_px: 0.4,
              median_reprojection_error_px: 0.3,
            },
            scale_calibrated: true,
            warnings: [],
            error: null,
          },
          room_estimation: {
            room_id: roomId,
            available: true,
            dimensions: estimateDims,
            scale_calibration: {
              reference,
              scale_factor: 1.2,
              unscaled_distance: 0.762,
              matched_point_ids: ['p1', 'p2'],
              endpoint_match_errors_px: [0.2, 0.3],
            },
            planes: [],
            points_total: 12,
            points_used: 10,
            warnings: [],
            error: null,
          },
        });
      }
      if (url === `/api/rooms/${roomId}/calibration` && method === 'PUT') {
        calibrationBody = JSON.parse(String(init?.body));
        return jsonResponse({
          ...awaitingRoom(roomId),
          reference_calibration: reference,
          calibration: calibrationBody,
        });
      }
      if (url === `/api/rooms/${roomId}/scene` && method === 'POST') {
        return jsonResponse(readyRoom(roomId));
      }
      return jsonResponse({ error: { code: 'ROOM_NOT_FOUND', message: 'missing' } }, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    const file = new File(['video-bytes'], 'tour.mp4', { type: 'video/mp4' });
    fireEvent.change(screen.getByTestId('upload-input'), { target: { files: [file] } });
    fireEvent.click(screen.getByTestId('upload-process-button'));

    await waitFor(
      () => expect(screen.getByTestId('room-status')).toHaveTextContent('Awaiting calibration'),
      { timeout: 2000 },
    );

    fireEvent.click(screen.getByTestId('tab-frames'));
    const preview = await screen.findByTestId('frame-preview');
    vi.spyOn(preview, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      right: 640,
      bottom: 360,
      width: 640,
      height: 360,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    } as DOMRect);
    fireEvent.click(preview, { clientX: 100, clientY: 100 });
    fireEvent.click(preview, { clientX: 200, clientY: 100 });
    expect(await screen.findByTestId('reference-valid')).toBeInTheDocument();

    fireEvent.click(screen.getByTestId('apply-reference'));
    const estimateCard = await screen.findByTestId('reference-estimate');
    expect(estimateCard).toHaveTextContent('10.00 ft');
    expect(estimateCard).toHaveTextContent('± 0.49 ft');
    expect(estimateCard).toHaveTextContent(/never satisfy/i);

    fireEvent.click(screen.getByTestId('use-reference-estimate'));
    await waitFor(() => expect(screen.getByTestId('draft-width')).toHaveValue(10));
    expect((screen.getByLabelText('Width (X) provenance') as HTMLSelectElement).value).toBe(
      'user_corrected',
    );

    fireEvent.click(screen.getByTestId('apply-calibration'));
    await waitFor(
      () => expect(screen.getByTestId('room-status')).toHaveTextContent('Ready'),
      { timeout: 2000 },
    );
    const payload = calibrationBody as {
      dimensions: Record<'width' | 'length' | 'height', { value_m: number; source: string }>;
    };
    expect(payload.dimensions.width.value_m).toBeCloseTo(3.048, 6);
    expect(payload.dimensions.width.source).toBe('user_corrected');
    expect(payload.dimensions.length.source).toBe('user_corrected');
    expect(payload.dimensions.height.source).toBe('user_corrected');

    const referenceCall = (fetchMock.mock.calls as Array<[RequestInfo | URL, RequestInit?]>).find(
      ([url, init]) =>
        String(url) === `/api/rooms/${roomId}/reference-calibration` && init?.method === 'PUT',
    );
    expect(referenceCall).toBeDefined();
    expect(JSON.parse(String(referenceCall?.[1]?.body))).toEqual(reference);
  });
});
