/**
 * TypeScript mirrors of the shared backend contracts in backend/app/schemas/.
 * These are shapes only — no endpoint behaviour is invented here.
 *
 * Internal units are meters; the UI converts to feet for display/input.
 */

export type MeasurementSource = 'vision_estimated' | 'user_measured' | 'user_corrected';
export type UserMeasurementSource = Extract<
  MeasurementSource,
  'user_measured' | 'user_corrected'
>;

export type DimensionAxis = 'width' | 'length' | 'height';

export type WallId =
  | 'floor'
  | 'ceiling'
  | 'wall_x_min'
  | 'wall_x_max'
  | 'wall_z_min'
  | 'wall_z_max';

export type RoomStatus =
  | 'uploaded'
  | 'processing_video'
  | 'processing_vision'
  | 'awaiting_calibration'
  | 'generating_scene'
  | 'ready'
  | 'failed';

export type StageName =
  | 'video'
  | 'vision'
  | 'reconstruction'
  | 'estimation'
  | 'calibration'
  | 'scene';
export type StageStatus = 'pending' | 'processing' | 'completed' | 'failed' | 'skipped';

export interface AssetRef {
  relative_path: string;
  url: string;
}

export interface WarningMessage {
  code: string;
  message: string;
  stage?: string | null;
}

export interface ErrorDetail {
  code: string;
  message: string;
  details?: Record<string, unknown> | null;
}

export interface StageState {
  stage: StageName;
  status: StageStatus;
  message?: string | null;
  warnings: WarningMessage[];
  error?: ErrorDetail | null;
}

export interface ProcessingState {
  room_id: string;
  status: RoomStatus;
  stages: StageState[];
  warnings: WarningMessage[];
  error?: ErrorDetail | null;
  updated_at: string;
}

export interface DimensionMeasurement {
  value_m: number;
  source: MeasurementSource;
  note?: string | null;
}

export interface RoomDimensions {
  width: DimensionMeasurement;
  length: DimensionMeasurement;
  height: DimensionMeasurement;
}

export interface ReferenceMeasurement {
  axis: DimensionAxis;
  value_m: number;
  source: UserMeasurementSource;
  label?: string | null;
}

export interface CalibrationRequest {
  dimensions: RoomDimensions;
  reference_measurement?: ReferenceMeasurement | null;
}

export interface PixelPoint {
  x_px: number;
  y_px: number;
}

/** Shared ReferenceCalibration contract (backend/app/schemas/reconstruction.py). */
export interface ReferenceCalibration {
  frame_id: string;
  point_a: PixelPoint;
  point_b: PixelPoint;
  known_length_m: number;
  source: UserMeasurementSource;
  label?: string | null;
}

export interface RoomScene {
  room_id: string;
  dimensions: RoomDimensions;
  reference_measurement?: ReferenceMeasurement | null;
  wall_textures: Partial<Record<WallId, AssetRef>>;
  glb: AssetRef;
  glb_size_bytes: number;
  generated_at: string;
  warnings: WarningMessage[];
}

export interface VideoMetadata {
  filename: string;
  content_type?: string | null;
  size_bytes: number;
  duration_s: number;
  width: number;
  height: number;
  fps: number;
  codec?: string | null;
}

export interface ExtractedFrame {
  frame_id: string;
  timestamp_s: number;
  image: AssetRef;
  width: number;
  height: number;
  blur_score: number;
}

export interface VideoProcessingResult {
  room_id: string;
  video: VideoMetadata;
  extracted_frames: ExtractedFrame[];
  selected_frames: ExtractedFrame[];
  warnings: WarningMessage[];
}

export interface PanoramaAsset {
  panorama_id: string;
  image: AssetRef;
  width: number;
  height: number;
  source_frame_ids: string[];
}

export interface WallImageCandidate {
  candidate_id: string;
  frame_id: string;
  wall: WallId | null;
  image: AssetRef;
  note?: string | null;
}

export interface VisualAssets {
  room_id: string;
  available: boolean;
  panoramas: PanoramaAsset[];
  wall_candidates: WallImageCandidate[];
  warnings: WarningMessage[];
  error?: string | null;
}

export interface DimensionEstimate {
  value_m: number;
  source: 'vision_estimated';
  uncertainty_m: number;
  verified: false;
  note?: string | null;
}

export interface EstimatedRoomDimensions {
  width: DimensionEstimate;
  length: DimensionEstimate;
  height: DimensionEstimate;
}

export interface ScaleCalibrationRecord {
  reference: ReferenceCalibration;
  scale_factor: number;
  unscaled_distance: number;
  matched_point_ids: [string, string];
  endpoint_match_errors_px: [number, number];
}

export interface PlaneEstimate {
  normal: [number, number, number];
  offset: number;
  inlier_count: number;
  rms_residual_m: number;
  role?: string | null;
}

export interface RoomEstimationResult {
  room_id: string;
  available: boolean;
  dimensions?: EstimatedRoomDimensions | null;
  scale_calibration?: ScaleCalibrationRecord | null;
  planes: PlaneEstimate[];
  points_total: number;
  points_used: number;
  warnings: WarningMessage[];
  error?: string | null;
}

export interface SparseReconstructionMetrics {
  registered_frames: number;
  point_count: number;
  observation_count: number;
  mean_reprojection_error_px?: number | null;
  median_reprojection_error_px?: number | null;
}

/** Compact SfM status embedded in RoomDetail (backend SparseReconstructionSummary). */
export interface SparseReconstructionSummary {
  room_id: string;
  available: boolean;
  registered_frame_ids: string[];
  metrics: SparseReconstructionMetrics;
  scale_calibrated: boolean;
  warnings: WarningMessage[];
  error?: string | null;
}

/** Full on-disk artifact shape (backend SparseReconstructionResult). */
export interface SparseReconstructionResult extends SparseReconstructionSummary {
  intrinsics?: Record<string, unknown> | null;
  cameras?: unknown[];
  points?: unknown[];
  observations?: unknown[];
}

export interface RoomDetail extends ProcessingState {
  created_at: string;
  video?: VideoMetadata | null;
  video_processing?: VideoProcessingResult | null;
  visual_assets?: VisualAssets | null;
  sparse_reconstruction?: SparseReconstructionSummary | null;
  reference_calibration?: ReferenceCalibration | null;
  room_estimation?: RoomEstimationResult | null;
  calibration?: CalibrationRequest | null;
  scene?: RoomScene | null;
}

export interface HealthResponse {
  status: 'ok';
}
