"""Background pipeline orchestration for uploaded room videos."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings
from app.schemas import (
    ErrorCode,
    ErrorDetail,
    RoomDetail,
    RoomStatus,
    SparseReconstructionMetrics,
    SparseReconstructionResult,
    SparseReconstructionSummary,
    StageName,
    StageState,
    StageStatus,
    VisualAssets,
    WarningMessage,
)
from app.services.sfm_reconstruction import reconstruct_sparse_scene
from app.services.video_processor import VideoProcessingError, process_video
from app.services.visual_reconstruction import process_visual_assets
from app.storage import RoomStore

logger = logging.getLogger("roomvision.orchestrator")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def stage_state(room: RoomDetail, name: StageName) -> StageState:
    for stage in room.stages:
        if stage.stage is name:
            return stage
    stage = StageState(stage=name, status=StageStatus.PENDING)
    room.stages.append(stage)
    return stage


def sync_room_warnings(room: RoomDetail) -> None:
    warnings: list[WarningMessage] = []
    for stage in room.stages:
        warnings.extend(stage.warnings)
    room.warnings = warnings


def _set_stage(
    room: RoomDetail,
    name: StageName,
    status: StageStatus,
    *,
    message: str | None = None,
    warnings: list[WarningMessage] | None = None,
    error: ErrorDetail | None = None,
) -> None:
    stage = stage_state(room, name)
    stage.status = status
    stage.message = message
    if warnings is not None:
        stage.warnings = list(warnings)
    stage.error = error


def _unavailable_reconstruction(room_id: str, message: str) -> SparseReconstructionResult:
    """Build an explicit unavailable SfM result after an unexpected failure."""

    return SparseReconstructionResult(
        room_id=room_id,
        available=False,
        intrinsics=None,
        registered_frame_ids=[],
        cameras=[],
        points=[],
        observations=[],
        metrics=SparseReconstructionMetrics(
            registered_frames=0,
            point_count=0,
            observation_count=0,
            mean_reprojection_error_px=None,
            median_reprojection_error_px=None,
        ),
        scale_calibrated=False,
        warnings=[
            WarningMessage(
                code="SFM_RECONSTRUCTION_UNAVAILABLE",
                message=message,
                stage="reconstruction",
            )
        ],
        error=message,
    )


def _skip_downstream_stages(room: RoomDetail, reason: str) -> None:
    for stage_name in (
        StageName.VISION,
        StageName.RECONSTRUCTION,
        StageName.ESTIMATION,
        StageName.CALIBRATION,
        StageName.SCENE,
    ):
        _set_stage(room, stage_name, StageStatus.SKIPPED, message=reason)


class RoomOrchestrator:
    """Runs video, vision and sparse reconstruction, persisting state transitions."""

    def __init__(self, store: RoomStore, settings: Settings) -> None:
        self.store = store
        self.settings = settings

    def process_room(self, room_id: str, video_path: Path) -> None:
        """Run video -> vision -> SfM and leave the room awaiting calibration.

        Fatal video errors move the room to ``failed`` with an ErrorDetail.
        Vision and SfM failures are non-fatal and the room still reaches
        ``awaiting_calibration`` so geometry can use fallback materials and
        manual dimensions.
        """

        try:
            if not self._process_video(room_id, video_path):
                return
            self._process_vision(room_id)
            self._process_reconstruction(room_id)
            self._finalize_awaiting_calibration(room_id)
        except Exception as exc:  # pragma: no cover - defensive top-level guard
            logger.exception("Unhandled pipeline error for room %s", room_id)
            error = ErrorDetail(
                code=ErrorCode.INTERNAL_ERROR,
                message=f"Unexpected processing failure: {exc}",
                details={"error_type": type(exc).__name__},
            )
            try:
                with self.store.room_lock(room_id):
                    room = self.store.load_room(room_id)
                    room.status = RoomStatus.FAILED
                    room.error = error
                    room.updated_at = utcnow()
                    sync_room_warnings(room)
                    self.store.save_room(room)
            except Exception:
                logger.exception("Could not persist failure state for room %s", room_id)

    def _process_video(self, room_id: str, video_path: Path) -> bool:
        room_dir = self.store.room_dir(room_id)
        try:
            video_result = process_video(
                video_path,
                room_id,
                room_dir,
                frame_interval_s=self.settings.frame_interval_s,
                max_frame_width=self.settings.max_frame_width,
                max_keyframes=self.settings.max_keyframes,
                max_video_size_mb=self.settings.max_video_size_mb,
            )
        except VideoProcessingError as exc:
            detail = exc.to_error_detail()
            logger.warning("Video processing failed for %s: %s", room_id, exc.message)
            with self.store.room_lock(room_id):
                room = self.store.load_room(room_id)
                _set_stage(
                    room,
                    StageName.VIDEO,
                    StageStatus.FAILED,
                    message=exc.message,
                    error=detail,
                )
                _skip_downstream_stages(room, "Skipped after video failure")
                room.status = RoomStatus.FAILED
                room.error = detail
                room.updated_at = utcnow()
                sync_room_warnings(room)
                self.store.save_room(room)
            return False
        except Exception as exc:
            detail = ErrorDetail(
                code=ErrorCode.VIDEO_PROCESSING_FAILED,
                message=f"Unexpected video processing failure: {exc}",
                details={"error_type": type(exc).__name__},
            )
            logger.exception("Unexpected video failure for %s", room_id)
            with self.store.room_lock(room_id):
                room = self.store.load_room(room_id)
                _set_stage(
                    room,
                    StageName.VIDEO,
                    StageStatus.FAILED,
                    message=detail.message,
                    error=detail,
                )
                _skip_downstream_stages(room, "Skipped after video failure")
                room.status = RoomStatus.FAILED
                room.error = detail
                room.updated_at = utcnow()
                sync_room_warnings(room)
                self.store.save_room(room)
            return False

        with self.store.room_lock(room_id):
            room = self.store.load_room(room_id)
            room.video = video_result.video
            room.video_processing = video_result
            _set_stage(
                room,
                StageName.VIDEO,
                StageStatus.COMPLETED,
                message=(
                    f"{len(video_result.extracted_frames)} extracted frame(s), "
                    f"{len(video_result.selected_frames)} keyframe(s)"
                ),
                warnings=video_result.warnings,
            )
            _set_stage(
                room,
                StageName.VISION,
                StageStatus.PROCESSING,
                message="Extracting visual assets and panoramas",
            )
            room.status = RoomStatus.PROCESSING_VISION
            room.error = None
            room.updated_at = utcnow()
            sync_room_warnings(room)
            self.store.save_room(room)
        return True

    def _process_vision(self, room_id: str) -> None:
        room_dir = self.store.room_dir(room_id)
        with self.store.room_lock(room_id):
            room = self.store.load_room(room_id)
            video_result = room.video_processing
        if video_result is None:
            return

        try:
            visual_result = process_visual_assets(video_result, room_id, room_dir)
        except Exception as exc:
            logger.exception("Unexpected vision failure for %s", room_id)
            warning = WarningMessage(
                code="VISUAL_PROCESSING_FAILED",
                message=f"Unexpected visual processing failure: {exc}",
                stage="vision",
            )
            visual_result = VisualAssets(
                room_id=room_id,
                available=False,
                panoramas=[],
                wall_candidates=[],
                warnings=[warning],
                error=warning.message,
            )

        with self.store.room_lock(room_id):
            room = self.store.load_room(room_id)
            room.visual_assets = visual_result
            if visual_result.available:
                _set_stage(
                    room,
                    StageName.VISION,
                    StageStatus.COMPLETED,
                    message=(
                        f"{len(visual_result.panoramas)} panorama(s), "
                        f"{len(visual_result.wall_candidates)} wall candidate(s)"
                    ),
                    warnings=visual_result.warnings,
                    error=None,
                )
            else:
                message = visual_result.error or "Visual processing did not produce usable assets"
                _set_stage(
                    room,
                    StageName.VISION,
                    StageStatus.FAILED,
                    message=message,
                    warnings=visual_result.warnings,
                    error=ErrorDetail(code=ErrorCode.VISUAL_PROCESSING_FAILED, message=message),
                )
            _set_stage(
                room,
                StageName.RECONSTRUCTION,
                StageStatus.PROCESSING,
                message="Running CPU-only sparse reconstruction (SfM)",
                warnings=[],
                error=None,
            )
            room.updated_at = utcnow()
            sync_room_warnings(room)
            self.store.save_room(room)

    def _process_reconstruction(self, room_id: str) -> None:
        room_dir = self.store.room_dir(room_id)
        with self.store.room_lock(room_id):
            room = self.store.load_room(room_id)
            video_result = room.video_processing
        if video_result is None:
            return

        try:
            reconstruction = reconstruct_sparse_scene(
                video_result,
                room_id,
                room_dir,
                assumed_horizontal_fov_deg=self.settings.assumed_horizontal_fov_deg,
            )
        except Exception as exc:
            logger.exception("Unexpected sparse reconstruction failure for %s", room_id)
            reconstruction = _unavailable_reconstruction(
                room_id, f"Unexpected sparse reconstruction failure: {exc}"
            )

        (room_dir / "sparse_reconstruction.json").write_text(
            reconstruction.model_dump_json(indent=2), encoding="utf-8"
        )

        with self.store.room_lock(room_id):
            room = self.store.load_room(room_id)
            room.sparse_reconstruction = SparseReconstructionSummary.from_result(
                reconstruction
            )
            metrics = reconstruction.metrics
            if reconstruction.available:
                _set_stage(
                    room,
                    StageName.RECONSTRUCTION,
                    StageStatus.COMPLETED,
                    message=(
                        f"{metrics.registered_frames} registered frame(s), "
                        f"{metrics.point_count} point(s)"
                    ),
                    warnings=reconstruction.warnings,
                    error=None,
                )
            else:
                message = reconstruction.error or "Sparse reconstruction unavailable"
                _set_stage(
                    room,
                    StageName.RECONSTRUCTION,
                    StageStatus.FAILED,
                    message=message,
                    warnings=reconstruction.warnings,
                    error=ErrorDetail(code=ErrorCode.RECONSTRUCTION_FAILED, message=message),
                )
            room.updated_at = utcnow()
            sync_room_warnings(room)
            self.store.save_room(room)

    def _finalize_awaiting_calibration(self, room_id: str) -> None:
        with self.store.room_lock(room_id):
            room = self.store.load_room(room_id)
            summary = room.sparse_reconstruction
            if summary is not None and summary.available:
                estimation_message = (
                    "Submit a two-point reference measurement for assisted room estimation"
                )
            elif summary is not None:
                estimation_message = (
                    "Sparse reconstruction unavailable; manual dimensions required"
                )
            else:
                estimation_message = "Reference estimation unavailable"
            _set_stage(
                room,
                StageName.ESTIMATION,
                StageStatus.PENDING,
                message=estimation_message,
                warnings=[],
                error=None,
            )
            _set_stage(
                room,
                StageName.CALIBRATION,
                StageStatus.PENDING,
                message="Awaiting user-confirmed room dimensions",
                warnings=[],
                error=None,
            )
            _set_stage(room, StageName.SCENE, StageStatus.PENDING, warnings=[], error=None)
            room.status = RoomStatus.AWAITING_CALIBRATION
            room.error = None
            room.updated_at = utcnow()
            sync_room_warnings(room)
            self.store.save_room(room)
