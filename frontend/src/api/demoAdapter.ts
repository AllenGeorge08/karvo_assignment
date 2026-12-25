import { BackendUnavailableError, RoomApiError } from './errors';
import type {
  AssetRef,
  CalibrationRequest,
  ExtractedFrame,
  ProcessingState,
  ReferenceCalibration,
  RoomDetail,
  RoomEstimationResult,
  RoomScene,
  RoomStatus,
  SparseReconstructionResult,
  SparseReconstructionSummary,
  StageState,
  VideoProcessingResult,
  VisualAssets,
  WallId,
  WarningMessage,
} from './types';

export interface RoomApi {
  readonly mode: 'demo' | 'live';
  readonly label: string;
  /** Returns the initial room if one can be loaded without user input. */
  loadInitialRoom(): Promise<RoomDetail | null>;
  getRoom(roomId: string): Promise<RoomDetail>;
  getRoomStatus(roomId: string): Promise<ProcessingState>;
  getScene(roomId: string): Promise<RoomScene>;
  uploadVideo(file: File): Promise<RoomDetail>;
  putReferenceCalibration(roomId: string, request: ReferenceCalibration): Promise<RoomDetail>;
  putCalibration(roomId: string, request: CalibrationRequest): Promise<RoomDetail>;
  generateScene(roomId: string): Promise<RoomDetail>;
  resolveAssetUrl(asset: AssetRef): string;
  getGlbUrl(scene: RoomScene): string;
}

function rewriteAsset(asset: AssetRef, base: string): AssetRef {
  return {
    relative_path: asset.relative_path,
    url: `${base}/${asset.relative_path.replace(/^\/+/, '')}`,
  };
}

function rewriteFrame(frame: ExtractedFrame, base: string): ExtractedFrame {
  return { ...frame, image: rewriteAsset(frame.image, base) };
}

function collectWarnings(stage: string, warnings: WarningMessage[] | undefined): WarningMessage[] {
  return (warnings ?? []).map((warning) => ({ ...warning, stage: warning.stage ?? stage }));
}

/**
 * DemoAdapter reads the actual generated demo-room artifacts synced from
 * storage/rooms/demo-room into public/demo by scripts/sync-demo-assets.mjs.
 * It never invents dimensions, progress or successful mutations.
 */
export class DemoAdapter implements RoomApi {
  readonly mode = 'demo' as const;
  readonly label = 'Demo assets (backend API not connected)';
  readonly roomId: string;
  private readonly base: string;
  private readonly fetchImpl: typeof fetch;
  private cached: RoomDetail | null = null;

  constructor(options?: {
    roomId?: string;
    base?: string;
    fetchImpl?: typeof fetch;
  }) {
    this.roomId = options?.roomId ?? 'demo-room';
    this.base = (options?.base ?? '/demo').replace(/\/+$/, '');
    this.fetchImpl = options?.fetchImpl ?? ((input, init) => fetch(input, init));
  }

  resolveAssetUrl(asset: AssetRef): string {
    return rewriteAsset(asset, this.base).url;
  }

  getGlbUrl(scene: RoomScene): string {
    // The sync script places the actual exported GLB at /demo/room.glb.
    void scene;
    return `${this.base}/room.glb`;
  }

  private async fetchJson<T>(path: string, required: true): Promise<T>;
  private async fetchJson<T>(path: string, required: false): Promise<T | null>;
  private async fetchJson<T>(path: string, required: boolean): Promise<T | null> {
    let response: Response;
    try {
      response = await this.fetchImpl(`${this.base}/${path}`, { cache: 'no-store' });
    } catch (error) {
      throw new RoomApiError(
        `Could not request ${this.base}/${path}: ${error instanceof Error ? error.message : String(error)}`,
        { code: 'ASSET_NOT_FOUND' },
      );
    }
    if (response.status === 404 && !required) return null;
    if (!response.ok) {
      throw new RoomApiError(
        `Failed to load ${this.base}/${path} (HTTP ${response.status})`,
        { code: response.status === 404 ? 'ASSET_NOT_FOUND' : 'INTERNAL_ERROR', status: response.status },
      );
    }

    // Vite's dev/preview server (and common SPA hosts) return index.html with
    // HTTP 200 for unknown paths. Optional artifacts that were not produced by
    // the backend (for example room_estimation.json) therefore arrive as HTML
    // instead of 404; treat that as "absent", not as malformed JSON.
    const contentType = (response.headers.get('content-type') ?? '').toLowerCase();
    if (!required && contentType && !contentType.includes('json')) {
      return null;
    }

    let text: string;
    try {
      text = await response.text();
    } catch {
      throw new RoomApiError(`Could not read ${this.base}/${path}`, { code: 'VALIDATION_ERROR' });
    }
    if (!required && /^\s*</.test(text)) {
      return null;
    }
    try {
      return JSON.parse(text) as T;
    } catch {
      throw new RoomApiError(`Invalid JSON in ${this.base}/${path}`, { code: 'VALIDATION_ERROR' });
    }
  }

  async loadInitialRoom(): Promise<RoomDetail | null> {
    return this.getRoom(this.roomId);
  }

  async getRoom(roomId: string): Promise<RoomDetail> {
    if (roomId !== this.roomId) {
      throw new RoomApiError(`Room "${roomId}" not found in demo assets`, {
        code: 'ROOM_NOT_FOUND',
        status: 404,
      });
    }
    if (this.cached) return this.cached;

    const [sceneRaw, videoRaw, visualRaw, sparseRaw, estimationRaw] = await Promise.all([
      this.fetchJson<RoomScene>('room_scene.json', true),
      this.fetchJson<VideoProcessingResult>('video_processing_result.json', true),
      this.fetchJson<VisualAssets>('visual_assets.json', true),
      this.fetchJson<SparseReconstructionResult>('sparse_reconstruction.json', false),
      this.fetchJson<RoomEstimationResult>('room_estimation.json', false),
    ]);

    // Rewrite asset URLs to the static /demo base without changing the
    // generated metadata values.
    const scene: RoomScene = {
      ...sceneRaw,
      glb: {
        relative_path: sceneRaw.glb.relative_path,
        url: `${this.base}/room.glb`,
      },
      wall_textures: Object.fromEntries(
        Object.entries(sceneRaw.wall_textures ?? {}).map(([wall, asset]) => [
          wall,
          asset ? rewriteAsset(asset, this.base) : asset,
        ]),
      ) as Partial<Record<WallId, AssetRef>>,
    };

    const videoProcessing: VideoProcessingResult = {
      ...videoRaw,
      extracted_frames: (videoRaw.extracted_frames ?? []).map((frame) => rewriteFrame(frame, this.base)),
      selected_frames: (videoRaw.selected_frames ?? []).map((frame) => rewriteFrame(frame, this.base)),
    };

    const visualAssets: VisualAssets = {
      ...visualRaw,
      panoramas: (visualRaw.panoramas ?? []).map((panorama) => ({
        ...panorama,
        image: rewriteAsset(panorama.image, this.base),
      })),
      wall_candidates: (visualRaw.wall_candidates ?? []).map((candidate) => ({
        ...candidate,
        image: rewriteAsset(candidate.image, this.base),
      })),
    };

    const sparseReconstruction = sparseRaw ?? null;
    const sparseSummary: SparseReconstructionSummary | null = sparseReconstruction
      ? {
          room_id: sparseReconstruction.room_id,
          available: sparseReconstruction.available,
          registered_frame_ids: sparseReconstruction.registered_frame_ids ?? [],
          metrics: sparseReconstruction.metrics,
          scale_calibrated: sparseReconstruction.scale_calibrated,
          warnings: collectWarnings('reconstruction', sparseReconstruction.warnings),
          error: sparseReconstruction.error ?? null,
        }
      : null;
    const roomEstimation = estimationRaw
      ? {
          ...estimationRaw,
          scale_calibration: estimationRaw.scale_calibration
            ? {
                ...estimationRaw.scale_calibration,
                reference: estimationRaw.scale_calibration.reference,
              }
            : estimationRaw.scale_calibration,
        }
      : null;
    const referenceCalibration = roomEstimation?.scale_calibration?.reference ?? null;

    const videoWarnings = collectWarnings('video', videoProcessing.warnings);
    const visualWarnings = collectWarnings('vision', visualAssets.warnings);
    const reconstructionWarnings = sparseSummary?.warnings ?? [];
    const estimationWarnings = collectWarnings('estimation', roomEstimation?.warnings);
    const sceneWarnings = collectWarnings('scene', scene.warnings);

    const reconstructionStage: StageState = sparseSummary
      ? sparseSummary.available
        ? {
            stage: 'reconstruction',
            status: 'completed',
            message: `${sparseSummary.metrics.registered_frames} registered frame(s), ${sparseSummary.metrics.point_count} point(s)`,
            warnings: reconstructionWarnings,
          }
        : {
            stage: 'reconstruction',
            status: 'failed',
            message: sparseSummary.error ?? 'Sparse reconstruction unavailable',
            warnings: reconstructionWarnings,
            error: {
              code: 'RECONSTRUCTION_FAILED',
              message: sparseSummary.error ?? 'Sparse reconstruction unavailable',
            },
          }
      : {
          stage: 'reconstruction',
          status: 'skipped',
          message: 'No sparse reconstruction artifact in the demo set',
          warnings: [],
        };

    const estimationStage: StageState = roomEstimation
      ? roomEstimation.available
        ? {
            stage: 'estimation',
            status: 'completed',
            message: 'Unverified visual estimate available (not user-confirmed)',
            warnings: estimationWarnings,
          }
        : {
            stage: 'estimation',
            status: 'failed',
            message: roomEstimation.error ?? 'Room estimation unavailable',
            warnings: estimationWarnings,
            error: {
              code: 'ROOM_ESTIMATION_FAILED',
              message: roomEstimation.error ?? 'Room estimation unavailable',
            },
          }
      : {
          stage: 'estimation',
          status: 'pending',
          message: sparseSummary?.available
            ? 'Submit a two-point reference measurement for assisted room estimation'
            : 'Sparse reconstruction unavailable; manual dimensions required',
          warnings: [],
        };

    const stages: StageState[] = [
      {
        stage: 'video',
        status: 'completed',
        message: `${videoProcessing.extracted_frames.length} extracted frame(s), ${videoProcessing.selected_frames.length} keyframe(s)`,
        warnings: videoWarnings,
      },
      {
        stage: 'vision',
        status: visualAssets.available ? 'completed' : 'failed',
        message: visualAssets.available
          ? `${visualAssets.panoramas.length} panorama(s), ${visualAssets.wall_candidates.length} wall candidate(s)`
          : visualAssets.error ?? 'Visual assets unavailable; geometry can still use fallback materials.',
        warnings: visualWarnings,
        error: visualAssets.available
          ? null
          : { code: 'VISUAL_PROCESSING_FAILED', message: visualAssets.error ?? 'Visual assets unavailable' },
      },
      reconstructionStage,
      estimationStage,
      {
        stage: 'calibration',
        status: 'completed',
        message: 'Dimensions recorded in the generated room_scene.json',
        warnings: [],
      },
      {
        stage: 'scene',
        status: 'completed',
        message: `GLB exported (${scene.glb_size_bytes} bytes)`,
        warnings: sceneWarnings,
      },
    ];

    const status: RoomStatus = 'ready';
    const warnings = [
      ...videoWarnings,
      ...visualWarnings,
      ...reconstructionWarnings,
      ...estimationWarnings,
      ...sceneWarnings,
    ];
    const calibration: CalibrationRequest | null = {
      dimensions: scene.dimensions,
      reference_measurement: scene.reference_measurement ?? null,
    };

    this.cached = {
      room_id: scene.room_id,
      status,
      stages,
      warnings,
      error: null,
      updated_at: scene.generated_at,
      created_at: scene.generated_at,
      video: videoProcessing.video,
      video_processing: videoProcessing,
      visual_assets: visualAssets,
      calibration,
      scene,
      sparse_reconstruction: sparseSummary,
      reference_calibration: referenceCalibration,
      room_estimation: roomEstimation,
    };
    return this.cached;
  }

  async getRoomStatus(roomId: string): Promise<ProcessingState> {
    const room = await this.getRoom(roomId);
    return {
      room_id: room.room_id,
      status: room.status,
      stages: room.stages,
      warnings: room.warnings,
      error: room.error ?? null,
      updated_at: room.updated_at,
    };
  }

  async getScene(roomId: string): Promise<RoomScene> {
    const room = await this.getRoom(roomId);
    if (!room.scene) {
      throw new RoomApiError('No generated scene is present in the demo artifacts', {
        code: 'INVALID_STATE',
        status: 409,
      });
    }
    return room.scene;
  }

  async uploadVideo(_file: File): Promise<RoomDetail> {
    throw new BackendUnavailableError(
      'Video upload requires the FastAPI backend (POST /api/rooms), which is not connected. Demo mode can only load the existing generated demo-room artifacts.',
    );
  }

  async putReferenceCalibration(_roomId: string, _request: ReferenceCalibration): Promise<RoomDetail> {
    throw new BackendUnavailableError(
      'Saving a reference calibration requires the FastAPI backend (PUT /api/rooms/{room_id}/reference-calibration), which is not connected. The local draft is validated only.',
    );
  }

  async putCalibration(_roomId: string, _request: CalibrationRequest): Promise<RoomDetail> {
    throw new BackendUnavailableError(
      'Saving calibration requires the FastAPI backend (PUT /api/rooms/{room_id}/calibration), which is not connected. The draft is validated locally only.',
    );
  }

  async generateScene(_roomId: string): Promise<RoomDetail> {
    throw new BackendUnavailableError(
      'Regenerating the scene requires the FastAPI backend (POST /api/rooms/{room_id}/scene), which is not connected.',
    );
  }
}
