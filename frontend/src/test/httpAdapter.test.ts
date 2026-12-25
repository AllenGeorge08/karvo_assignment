import { describe, expect, it, vi } from 'vitest';
import { HttpRoomApi } from '../api/httpAdapter';
import type {
  CalibrationRequest,
  RoomDetail,
  RoomScene,
} from '../api/types';

function makeDimensions() {
  return {
    width: { value_m: 3.048, source: 'user_measured' as const, note: null },
    length: { value_m: 6.096, source: 'user_measured' as const, note: null },
    height: { value_m: 2.4384, source: 'user_measured' as const, note: null },
  };
}

function makeScene(roomId: string): RoomScene {
  return {
    room_id: roomId,
    dimensions: makeDimensions(),
    reference_measurement: null,
    wall_textures: {
      floor: {
        relative_path: 'scene/floor.jpg',
        url: `/api/rooms/${roomId}/assets/scene/floor.jpg`,
      },
    },
    glb: {
      relative_path: 'scene/room.glb',
      url: `/api/rooms/${roomId}/glb`,
    },
    glb_size_bytes: 4096,
    generated_at: '2026-12-24T12:00:00Z',
    warnings: [],
  };
}

function makeRoom(roomId: string, status: RoomDetail['status']): RoomDetail {
  const scene = status === 'ready' ? makeScene(roomId) : null;
  return {
    room_id: roomId,
    status,
    stages: [],
    warnings: [],
    error: null,
    updated_at: '2026-12-24T12:00:00Z',
    created_at: '2026-12-24T12:00:00Z',
    video_processing:
      status === 'awaiting_calibration' || status === 'ready'
        ? {
            room_id: roomId,
            video: {
              filename: 'tour.mp4',
              content_type: 'video/mp4',
              size_bytes: 100,
              duration_s: 5,
              width: 640,
              height: 360,
              fps: 30,
              codec: 'h264',
            },
            extracted_frames: [
              {
                frame_id: 'frame_0001',
                timestamp_s: 0,
                image: {
                  relative_path: 'frames/frame_0001.jpg',
                  url: `/api/rooms/${roomId}/assets/frames/frame_0001.jpg`,
                },
                width: 640,
                height: 360,
                blur_score: 12.5,
              },
            ],
            selected_frames: [],
            warnings: [],
          }
        : null,
    visual_assets:
      status === 'awaiting_calibration' || status === 'ready'
        ? {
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
          }
        : null,
    calibration: null,
    scene,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const calibration: CalibrationRequest = {
  dimensions: makeDimensions(),
  reference_measurement: null,
};

describe('HttpRoomApi', () => {
  it('uses API-relative paths and keeps asset URLs unchanged when baseUrl is empty', async () => {
    const scene = makeScene('room-1');
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if ((init?.method ?? 'GET') === 'GET' && url === '/api/rooms/room-1') {
        return jsonResponse(makeRoom('room-1', 'ready'));
      }
      if (url === '/api/rooms/room-1/scene' && (init?.method ?? 'GET') === 'GET') {
        return jsonResponse(scene);
      }
      if (url === '/api/rooms/room-1/scene' && init?.method === 'POST') {
        return jsonResponse(makeRoom('room-1', 'ready'));
      }
      return jsonResponse({ error: { code: 'ROOM_NOT_FOUND', message: 'missing' } }, 404);
    }) as unknown as typeof fetch;

    const adapter = new HttpRoomApi({ fetchImpl });
    const room = await adapter.getRoom('room-1');
    expect(fetchImpl).toHaveBeenCalledWith('/api/rooms/room-1', undefined);
    expect(room.video_processing?.extracted_frames[0].image.url).toBe(
      '/api/rooms/room-1/assets/frames/frame_0001.jpg',
    );
    expect(room.visual_assets?.panoramas[0].image.url).toBe(
      '/api/rooms/room-1/assets/vision/panorama_0001.jpg',
    );
    expect(room.scene?.glb.url).toBe('/api/rooms/room-1/glb');
    expect(adapter.getGlbUrl(room.scene!)).toBe('/api/rooms/room-1/glb');
    expect(adapter.resolveAssetUrl(room.scene!.wall_textures.floor!)).toBe(
      '/api/rooms/room-1/assets/scene/floor.jpg',
    );

    const fetchedScene = await adapter.getScene('room-1');
    expect(fetchedScene.glb.url).toBe('/api/rooms/room-1/glb');

    const generated = await adapter.generateScene('room-1');
    expect(generated.status).toBe('ready');
    expect(generated.scene?.glb.url).toBe('/api/rooms/room-1/glb');
    expect(fetchImpl).toHaveBeenCalledWith('/api/rooms/room-1/scene', { method: 'POST' });
  });

  it('rewrites every AssetRef URL when baseUrl is non-empty', async () => {
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === 'http://localhost:8000/api/rooms' && init?.method === 'POST') {
        return jsonResponse(makeRoom('room-2', 'awaiting_calibration'), 201);
      }
      if (url === 'http://localhost:8000/api/rooms/room-2/calibration' && init?.method === 'PUT') {
        return jsonResponse(makeRoom('room-2', 'awaiting_calibration'));
      }
      if (url === 'http://localhost:8000/api/rooms/room-2/scene' && init?.method === 'POST') {
        return jsonResponse(makeRoom('room-2', 'ready'));
      }
      if (url === 'http://localhost:8000/api/rooms/room-2/scene' && (init?.method ?? 'GET') === 'GET') {
        return jsonResponse(makeScene('room-2'));
      }
      if (url === 'http://localhost:8000/api/rooms/room-2' && (init?.method ?? 'GET') === 'GET') {
        return jsonResponse(makeRoom('room-2', 'ready'));
      }
      return jsonResponse({ error: { code: 'ROOM_NOT_FOUND', message: 'missing' } }, 404);
    }) as unknown as typeof fetch;

    const adapter = new HttpRoomApi({
      baseUrl: 'http://localhost:8000/',
      fetchImpl,
    });
    const uploaded = await adapter.uploadVideo(
      new File(['video'], 'tour.mp4', { type: 'video/mp4' }),
    );
    expect(uploaded.video_processing?.extracted_frames[0].image.url).toBe(
      'http://localhost:8000/api/rooms/room-2/assets/frames/frame_0001.jpg',
    );
    expect(uploaded.visual_assets?.panoramas[0].image.url).toBe(
      'http://localhost:8000/api/rooms/room-2/assets/vision/panorama_0001.jpg',
    );

    const calibrated = await adapter.putCalibration('room-2', calibration);
    expect(calibrated.video_processing?.extracted_frames[0].image.url).toBe(
      'http://localhost:8000/api/rooms/room-2/assets/frames/frame_0001.jpg',
    );

    const generated = await adapter.generateScene('room-2');
    expect(generated.scene?.glb.url).toBe('http://localhost:8000/api/rooms/room-2/glb');
    expect(generated.scene?.wall_textures.floor?.url).toBe(
      'http://localhost:8000/api/rooms/room-2/assets/scene/floor.jpg',
    );
    expect(adapter.getGlbUrl(generated.scene!)).toBe('http://localhost:8000/api/rooms/room-2/glb');
    expect(adapter.resolveAssetUrl(generated.scene!.wall_textures.floor!)).toBe(
      'http://localhost:8000/api/rooms/room-2/assets/scene/floor.jpg',
    );

    const fetchedScene = await adapter.getScene('room-2');
    expect(fetchedScene.glb.url).toBe('http://localhost:8000/api/rooms/room-2/glb');
  });

  it('uploads the video as multipart form data under the `video` field', async () => {
    let capturedBody: unknown;
    let capturedMethod: string | undefined;
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(String(input)).toBe('/api/rooms');
      capturedBody = init?.body;
      capturedMethod = init?.method;
      return jsonResponse(makeRoom('room-3', 'processing_video'), 201);
    }) as unknown as typeof fetch;

    const adapter = new HttpRoomApi({ fetchImpl });
    const file = new File(['video-bytes'], 'walkthrough.mp4', { type: 'video/mp4' });
    const room = await adapter.uploadVideo(file);

    expect(capturedMethod).toBe('POST');
    expect(capturedBody).toBeInstanceOf(FormData);
    const uploaded = (capturedBody as FormData).get('video');
    expect(uploaded).toBeInstanceOf(File);
    expect((uploaded as File).name).toBe('walkthrough.mp4');
    expect(room.status).toBe('processing_video');
  });

  it('parses the shared ErrorResponse envelope into RoomApiError', async () => {
    const fetchImpl = vi.fn(async () =>
      jsonResponse(
        {
          error: {
            code: 'INVALID_STATE',
            message: 'Calibration cannot be saved while room status is processing_video',
            details: { status: 'processing_video' },
          },
        },
        409,
      ),
    ) as unknown as typeof fetch;

    const adapter = new HttpRoomApi({ fetchImpl });
    await expect(adapter.putCalibration('room-4', calibration)).rejects.toMatchObject({
      name: 'RoomApiError',
      code: 'INVALID_STATE',
      status: 409,
      message: 'Calibration cannot be saved while room status is processing_video',
      details: { status: 'processing_video' },
    });
  });

  it('generateScene returns the RoomDetail payload from POST /scene', async () => {
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(String(input)).toBe('/api/rooms/room-5/scene');
      expect(init?.method).toBe('POST');
      return jsonResponse(makeRoom('room-5', 'ready'));
    }) as unknown as typeof fetch;

    const adapter = new HttpRoomApi({ fetchImpl });
    const detail = await adapter.generateScene('room-5');
    expect(detail.room_id).toBe('room-5');
    expect(detail.status).toBe('ready');
    expect(detail.scene?.glb.relative_path).toBe('scene/room.glb');
    expect(detail.scene?.glb.url).toBe('/api/rooms/room-5/glb');
  });

  it('PUTs reference-calibration and treats available=false estimation as a 200 success', async () => {
    const reference = {
      frame_id: 'frame_0001',
      point_a: { x_px: 10, y_px: 20 },
      point_b: { x_px: 110, y_px: 20 },
      known_length_m: 0.9144,
      source: 'user_measured' as const,
      label: 'Door width',
    };
    let capturedBody: unknown;
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(String(input)).toBe('/api/rooms/room-6/reference-calibration');
      expect(init?.method).toBe('PUT');
      capturedBody = init?.body;
      return jsonResponse({
        ...makeRoom('room-6', 'awaiting_calibration'),
        reference_calibration: reference,
        sparse_reconstruction: {
          room_id: 'room-6',
          available: true,
          registered_frame_ids: ['frame_0001'],
          metrics: {
            registered_frames: 1,
            point_count: 10,
            observation_count: 20,
            mean_reprojection_error_px: 0.5,
            median_reprojection_error_px: 0.4,
          },
          scale_calibrated: true,
          warnings: [],
          error: null,
        },
        room_estimation: {
          room_id: 'room-6',
          available: false,
          dimensions: null,
          scale_calibration: null,
          planes: [],
          points_total: 10,
          points_used: 0,
          warnings: [],
          error: 'Insufficient planar support for a defensible room estimate',
        },
      });
    }) as unknown as typeof fetch;

    const adapter = new HttpRoomApi({ fetchImpl });
    const updated = await adapter.putReferenceCalibration('room-6', reference);

    expect(JSON.parse(String(capturedBody))).toEqual(reference);
    expect(updated.status).toBe('awaiting_calibration');
    expect(updated.reference_calibration).toEqual(reference);
    expect(updated.sparse_reconstruction?.scale_calibrated).toBe(true);
    expect(updated.room_estimation?.available).toBe(false);
  });

  it('surfaces rejected reference-calibration errors with their backend code', async () => {
    const fetchImpl = vi.fn(async () =>
      jsonResponse(
        {
          error: {
            code: 'INVALID_DIMENSIONS',
            message: 'Reference endpoints do not match reconstructed points',
          },
        },
        422,
      ),
    ) as unknown as typeof fetch;

    const adapter = new HttpRoomApi({ fetchImpl });
    await expect(
      adapter.putReferenceCalibration('room-7', {
        frame_id: 'frame_0001',
        point_a: { x_px: 0, y_px: 0 },
        point_b: { x_px: 10, y_px: 10 },
        known_length_m: 1,
        source: 'user_measured',
        label: null,
      }),
    ).rejects.toMatchObject({
      name: 'RoomApiError',
      code: 'INVALID_DIMENSIONS',
      status: 422,
    });
  });
});
