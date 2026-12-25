import { readFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it, vi } from 'vitest';
import { BackendUnavailableError } from '../api/errors';
import { DemoAdapter } from '../api/demoAdapter';
import type { RoomScene, VideoProcessingResult, VisualAssets } from '../api/types';

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const demoRoot = path.join(frontendRoot, 'public/demo');

function readJson<T>(name: string): T {
  return JSON.parse(readFileSync(path.join(demoRoot, name), 'utf8')) as T;
}

function createDiskFetch(): typeof fetch {
  return vi.fn(async (input: RequestInfo | URL) => {
    const raw = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const relative = raw.replace(/^\/demo\//, '');
    const file = path.join(demoRoot, relative);
    if (!existsSync(file)) {
      return new Response('not found', { status: 404 });
    }
    return new Response(readFileSync(file), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
  }) as unknown as typeof fetch;
}

describe('DemoAdapter with synced actual artifacts', () => {
  it('requires synced demo artifacts to exist', () => {
    expect(existsSync(path.join(demoRoot, 'room_scene.json'))).toBe(true);
    expect(existsSync(path.join(demoRoot, 'room.glb'))).toBe(true);
  });

  it('loads actual generated scene metadata and rewrites asset URLs to /demo', async () => {
    const sceneFile = readJson<RoomScene>('room_scene.json');
    const adapter = new DemoAdapter({ fetchImpl: createDiskFetch() });
    const room = await adapter.loadInitialRoom();

    expect(room).not.toBeNull();
    if (!room) return;
    expect(room.room_id).toBe(sceneFile.room_id);
    expect(room.status).toBe('ready');
    expect(room.scene?.dimensions).toEqual(sceneFile.dimensions);
    expect(room.scene?.glb.url).toBe('/demo/room.glb');
    expect(adapter.getGlbUrl(room.scene!)).toBe('/demo/room.glb');
    expect(room.video_processing?.extracted_frames.length).toBeGreaterThan(0);
    expect(room.video_processing?.extracted_frames[0].image.url).toMatch(/^\/demo\/frames\//);
    expect(room.visual_assets?.panoramas[0]?.image.url).toMatch(/^\/demo\/vision\//);
    expect(room.stages.map((stage) => stage.stage)).toEqual([
      'video',
      'vision',
      'reconstruction',
      'estimation',
      'calibration',
      'scene',
    ]);
    // Optional artifacts absent in this artifact set are handled as null, and
    // the demo stage list reflects the real sparse artifact without inventing
    // an estimate.
    expect(room.room_estimation ?? null).toBeNull();
    expect(room.reference_calibration ?? null).toBeNull();
    expect(room.sparse_reconstruction?.available).toBe(true);
    expect(room.stages.find((stage) => stage.stage === 'reconstruction')?.status).toBe('completed');
    expect(room.stages.find((stage) => stage.stage === 'estimation')?.status).toBe('pending');
  });

  it('matches the actual synced files counts', async () => {
    const videoFile = readJson<VideoProcessingResult>('video_processing_result.json');
    const visualFile = readJson<VisualAssets>('visual_assets.json');
    const adapter = new DemoAdapter({ fetchImpl: createDiskFetch() });
    const room = await adapter.getRoom('demo-room');
    expect(room.video_processing?.extracted_frames.length).toBe(videoFile.extracted_frames.length);
    expect(room.video_processing?.selected_frames.length).toBe(videoFile.selected_frames.length);
    expect(room.visual_assets?.panoramas.length).toBe(visualFile.panoramas.length);
    expect(room.visual_assets?.wall_candidates.length).toBe(visualFile.wall_candidates.length);
  });

  it('does not fake upload or calibration mutations', async () => {
    const adapter = new DemoAdapter({ fetchImpl: createDiskFetch() });
    const file = new File(['x'], 'room.mp4', { type: 'video/mp4' });
    await expect(adapter.uploadVideo(file)).rejects.toBeInstanceOf(BackendUnavailableError);
    await expect(
      adapter.putReferenceCalibration('demo-room', {
        frame_id: 'frame_0001',
        point_a: { x_px: 10, y_px: 20 },
        point_b: { x_px: 110, y_px: 20 },
        known_length_m: 0.9144,
        source: 'user_measured',
        label: null,
      }),
    ).rejects.toBeInstanceOf(BackendUnavailableError);
    await expect(
      adapter.putCalibration('demo-room', {
        dimensions: {
          width: { value_m: 3, source: 'user_measured' },
          length: { value_m: 6, source: 'user_measured' },
          height: { value_m: 2.4, source: 'user_measured' },
        },
      }),
    ).rejects.toBeInstanceOf(BackendUnavailableError);
    await expect(adapter.generateScene('demo-room')).rejects.toBeInstanceOf(BackendUnavailableError);
  });

  it('treats an SPA HTML fallback for absent optional artifacts as absent, not invalid JSON', async () => {
    const htmlFallbackFetch = vi.fn(async (input: RequestInfo | URL) => {
      const raw = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      const relative = raw.replace(/^\/demo\//, '');
      const file = path.join(demoRoot, relative);
      if (!existsSync(file)) {
        // This mirrors Vite dev/preview: unknown paths return index.html with 200.
        return new Response(
          '<!doctype html><html><body><div id="root"></div><script type="module" src="/src/main.tsx"></script></body></html>',
          { status: 200, headers: { 'Content-Type': 'text/html' } },
        );
      }
      return new Response(readFileSync(file), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    }) as unknown as typeof fetch;

    const adapter = new DemoAdapter({ fetchImpl: htmlFallbackFetch });
    const room = await adapter.loadInitialRoom();

    expect(room).not.toBeNull();
    expect(room?.room_estimation ?? null).toBeNull();
    expect(room?.sparse_reconstruction).not.toBeNull();
    expect(room?.scene?.dimensions).toEqual(readJson<RoomScene>('room_scene.json').dimensions);
  });

  it('still reports actual malformed JSON artifacts explicitly', async () => {
    const malformedFetch = vi.fn(async (input: RequestInfo | URL) => {
      const raw = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      if (raw.endsWith('/room_scene.json')) {
        return new Response('{not valid json', {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      const relative = raw.replace(/^\/demo\//, '');
      const file = path.join(demoRoot, relative);
      if (!existsSync(file)) return new Response('not found', { status: 404 });
      return new Response(readFileSync(file), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    }) as unknown as typeof fetch;

    const adapter = new DemoAdapter({ fetchImpl: malformedFetch });
    await expect(adapter.loadInitialRoom()).rejects.toMatchObject({
      code: 'VALIDATION_ERROR',
      message: expect.stringContaining('Invalid JSON in /demo/room_scene.json'),
    });
  });

  it('reports missing assets explicitly', async () => {
    const adapter = new DemoAdapter({ fetchImpl: createDiskFetch() });
    await expect(adapter.getRoom('unknown-room')).rejects.toMatchObject({ code: 'ROOM_NOT_FOUND' });
  });

  it('ships the actual binary GLB with six room surfaces and matching size', () => {
    const sceneFile = readJson<RoomScene>('room_scene.json');
    const glb = readFileSync(path.join(demoRoot, 'room.glb'));
    expect(glb.length).toBe(sceneFile.glb_size_bytes);
    expect(glb.subarray(0, 4).toString('ascii')).toBe('glTF');
    const jsonLength = glb.readUInt32LE(12);
    const gltf = JSON.parse(glb.subarray(20, 20 + jsonLength).toString('utf8')) as {
      meshes: Array<{ name: string }>;
    };
    const names = gltf.meshes.map((mesh) => mesh.name).sort();
    expect(names).toEqual(
      ['ceiling', 'floor', 'wall_x_max', 'wall_x_min', 'wall_z_max', 'wall_z_min'].sort(),
    );
  });
});
