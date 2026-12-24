Video Processing.

Video processing pipeline implemented and verified.
Files added
- backend/app/services/frame_selector.py — Laplacian blur scoring, deterministic 32×32 signature deduplication, timeline-bucketed keyframe selection
- backend/app/services/video_processor.py — process_video(...) -> VideoProcessingResult
- backend/tests/test_video_processor.py — 17 synthetic-video tests
Integration contract
process_video(
    video_path: Path,
    room_id: str,
    room_storage_dir: Path,
    *,
    frame_interval_s: float = 1.0,
    max_frame_width: int = 1280,
    max_keyframes: int = 24,
    max_video_size_mb: float = 500.0,
) -> VideoProcessingResult
- Fatal failures raise VideoProcessingError with .code (ErrorCode) and .to_error_detail()
- Frames write to storage/rooms/{room_id}/frames/frame_XXXX.jpg
- Asset refs match the API convention: relative_path="frames/...", url="/api/rooms/{room_id}/assets/frames/..."
- Vision consumes result.selected_frames
- No shared schemas were modified
Verification
17 passed in 1.03s
via pytest backend/tests/test_video_processor.py -q.
Known limitations: sequential decoding trades CPU time for deterministic sampling; the blur/duplicate thresholds are configurable heuristics; extracted_frames contains all sampled frames while selected_frames contains the filtered keyframes.

---

# Geometry

Geometry pipeline implemented and verified.

## Files added
- `backend/app/services/geometry_estimator.py` — dimension validation and coordinate/bounds helpers
- `backend/app/services/calibration.py` — calibration validation with provenance preservation
- `backend/app/services/scene_generator.py` — rectangular room mesh generation, texture handling, GLB export/reload validation
- `backend/tests/test_geometry.py` — 35 synthetic geometry tests

## Integration contract
```python
generate_scene(
    room_id: str,
    calibration: CalibrationRequest,
    room_storage_dir: str | Path,
    visual_assets: VisualAssets | None = None,
    *,
    generated_at: datetime | None = None,
) -> RoomScene
```

- Call after user calibration; coordinate convention is X = width, Y = height, Z = length with origin at floor-level corner `(0, 0, 0)`.
- Fatal failures raise `GeometryError` carrying shared `ErrorCode` and `.to_error_detail()`.
- Writes `storage/rooms/{room_id}/scene/room.glb` and optional `scene/textures/*`.
- GLB download URL: `/api/rooms/{room_id}/glb`; copied textures: `/api/rooms/{room_id}/assets/scene/textures/...`.
- Only wall candidates with an explicit matching `WallId` are used as textures; unlabeled candidates are ignored with warnings and neutral fallback materials are used.
- Reference measurements are retained as calibration context only and are never extrapolated into other dimensions.
- No shared schemas were modified.

## Contract mismatches / assumptions
- `GeometryError` is internal and must be mapped by the orchestrator to `ErrorDetail`/HTTP errors.
- Current vision implementation emits unlabeled wall candidates (`wall=None`), so geometry will typically use neutral fallback materials despite available visual assets.
- `RoomScene.wall_textures` accepts any `WallId`, including floor and ceiling surfaces.
- No generation-request schema exists; service parameters are passed directly by the orchestrator.
- `RoomScene` has no separate room metadata field beyond `dimensions`, `reference_measurement`, and `warnings`.

## Verification
```text
.venv/bin/python -m pytest backend/tests/test_geometry.py -q
35 passed in 1.63s

.venv/bin/python -m pytest backend/tests -q
97 passed in 5.94s
```

## Known limitations
- Rectangular six-surface rooms only; no wall thickness, openings, doors, windows, or non-rectangular geometry.
- Simple planar UV mapping; no perspective rectification or orientation inference.
- Unlabeled wall candidates are never assigned to walls.
- Reference measurement is stored as context only and never derives scale.
- Practical dimension validation bounds are `0.1 m`–`100 m`, not physical guarantees.
- Scene publishing uses directory rename with backup restoration; safe against normal exceptions/reruns but not guaranteed against abrupt power loss or crashes mid-rename.
- No GPU, network, paid APIs, or external models used.


- Validation assumes the frozen inward-normal convention and the six coordinate-based WallId surfaces.
- Reload orientation validation relies on exported GLB geometry names matching WallId values; matching names are preserved by the current export.
- Materials remain double-sided for viewer robustness even though geometry normals are verified inward-facing.
- No non-rectangular geometry or transformed-node support was added.