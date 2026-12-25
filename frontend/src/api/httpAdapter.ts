import { RoomApiError } from './errors';
import type { RoomApi } from './demoAdapter';
import type {
  AssetRef,
  CalibrationRequest,
  ErrorDetail,
  ExtractedFrame,
  ProcessingState,
  ReferenceCalibration,
  RoomDetail,
  RoomScene,
  WallId,
} from './types';

interface ErrorEnvelope {
  error?: ErrorDetail;
}

function rewriteAsset(asset: AssetRef, base: string): AssetRef {
  if (!base) return asset;
  if (/^https?:\/\//i.test(asset.url)) return asset;
  const url = asset.url.startsWith('/') ? asset.url : `/${asset.url}`;
  return { ...asset, url: `${base}${url}` };
}

function rewriteFrame(frame: ExtractedFrame, base: string): ExtractedFrame {
  return { ...frame, image: rewriteAsset(frame.image, base) };
}

function rewriteScene(scene: RoomScene, base: string): RoomScene {
  if (!base) return scene;
  return {
    ...scene,
    glb: rewriteAsset(scene.glb, base),
    wall_textures: Object.fromEntries(
      Object.entries(scene.wall_textures ?? {}).map(([wall, asset]) => [
        wall,
        asset ? rewriteAsset(asset, base) : asset,
      ]),
    ) as Partial<Record<WallId, AssetRef>>,
  };
}

function rewriteRoomDetail(room: RoomDetail, base: string): RoomDetail {
  if (!base) return room;
  return {
    ...room,
    video_processing: room.video_processing
      ? {
          ...room.video_processing,
          extracted_frames: (room.video_processing.extracted_frames ?? []).map((frame) =>
            rewriteFrame(frame, base),
          ),
          selected_frames: (room.video_processing.selected_frames ?? []).map((frame) =>
            rewriteFrame(frame, base),
          ),
        }
      : room.video_processing,
    visual_assets: room.visual_assets
      ? {
          ...room.visual_assets,
          panoramas: (room.visual_assets.panoramas ?? []).map((panorama) => ({
            ...panorama,
            image: rewriteAsset(panorama.image, base),
          })),
          wall_candidates: (room.visual_assets.wall_candidates ?? []).map((candidate) => ({
            ...candidate,
            image: rewriteAsset(candidate.image, base),
          })),
        }
      : room.visual_assets,
    scene: room.scene ? rewriteScene(room.scene, base) : room.scene,
  };
}

/**
 * Adapter for the FastAPI HTTP API documented in architecture.md.
 *
 * The default baseUrl is '' so URLs stay same-origin/API-relative and are
 * handled by the Vite dev/preview proxy. A non-empty baseUrl (for example
 * http://localhost:8000) is prefixed to every asset/GLB URL.
 */
export class HttpRoomApi implements RoomApi {
  readonly mode = 'live' as const;
  readonly label = 'Live FastAPI backend';
  private readonly base: string;
  private readonly fetchImpl: typeof fetch;

  constructor(options?: { baseUrl?: string; fetchImpl?: typeof fetch }) {
    this.base = (options?.baseUrl ?? '').replace(/\/+$/, '');
    this.fetchImpl = options?.fetchImpl ?? ((input, init) => fetch(input, init));
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    let response: Response;
    try {
      response = await this.fetchImpl(`${this.base}${path}`, init);
    } catch (error) {
      throw new RoomApiError(
        `Backend request failed: ${error instanceof Error ? error.message : String(error)}`,
        { code: 'INTERNAL_ERROR' },
      );
    }
    if (!response.ok) {
      let detail: ErrorDetail | undefined;
      try {
        const body = (await response.json()) as ErrorEnvelope;
        detail = body.error;
      } catch {
        // Non-JSON error body; fall through with HTTP status only.
      }
      throw new RoomApiError(
        detail?.message ?? `Backend returned HTTP ${response.status}`,
        {
          code: detail?.code ?? 'INTERNAL_ERROR',
          status: response.status,
          details: detail?.details ?? null,
        },
      );
    }
    return (await response.json()) as T;
  }

  async loadInitialRoom(): Promise<RoomDetail | null> {
    // Live mode discovers rooms through upload; nothing is fabricated.
    return null;
  }

  async getRoom(roomId: string): Promise<RoomDetail> {
    const room = await this.request<RoomDetail>(`/api/rooms/${encodeURIComponent(roomId)}`);
    return rewriteRoomDetail(room, this.base);
  }

  getRoomStatus(roomId: string): Promise<ProcessingState> {
    return this.request<ProcessingState>(`/api/rooms/${encodeURIComponent(roomId)}/status`);
  }

  async getScene(roomId: string): Promise<RoomScene> {
    const scene = await this.request<RoomScene>(`/api/rooms/${encodeURIComponent(roomId)}/scene`);
    return rewriteScene(scene, this.base);
  }

  async uploadVideo(file: File): Promise<RoomDetail> {
    const form = new FormData();
    form.append('video', file, file.name);
    const room = await this.request<RoomDetail>('/api/rooms', { method: 'POST', body: form });
    return rewriteRoomDetail(room, this.base);
  }

  async putCalibration(roomId: string, request: CalibrationRequest): Promise<RoomDetail> {
    const room = await this.request<RoomDetail>(
      `/api/rooms/${encodeURIComponent(roomId)}/calibration`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return rewriteRoomDetail(room, this.base);
  }

  async putReferenceCalibration(
    roomId: string,
    request: ReferenceCalibration,
  ): Promise<RoomDetail> {
    // 200 is a success even when room_estimation.available is false; a 409/422
    // surfaces through RoomApiError as usual.
    const room = await this.request<RoomDetail>(
      `/api/rooms/${encodeURIComponent(roomId)}/reference-calibration`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return rewriteRoomDetail(room, this.base);
  }

  async generateScene(roomId: string): Promise<RoomDetail> {
    const room = await this.request<RoomDetail>(
      `/api/rooms/${encodeURIComponent(roomId)}/scene`,
      { method: 'POST' },
    );
    return rewriteRoomDetail(room, this.base);
  }

  resolveAssetUrl(asset: AssetRef): string {
    return rewriteAsset(asset, this.base).url;
  }

  getGlbUrl(scene: RoomScene): string {
    return rewriteAsset(scene.glb, this.base).url;
  }
}
