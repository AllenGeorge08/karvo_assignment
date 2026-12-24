
---
name: video-processing
description: Video ingestion, FFmpeg, OpenCV frame extraction, blur detection, temporal sampling and keyframe selection for RoomVision.
---

# Video Processing Skill

## Objective
Convert room walkthrough videos into representative, high-quality frames.

## Stack
- Python
- FFmpeg
- OpenCV
- NumPy
- Pydantic

## Implementation rules
1. Validate video formats and file sizes.
2. Extract metadata before processing.
3. Sample frames using configurable intervals.
4. Resize images without changing aspect ratio.
5. Calculate blur scores using Laplacian variance.
6. Remove near-duplicate frames.
7. Preserve frame timestamps.
8. Save frames using room-specific paths.

## Engineering constraints
- CPU-only execution.
- Avoid loading the entire video into memory.
- Handle corrupt and unsupported videos.
- Keep processing deterministic where possible.
- Do not modify shared schemas.

## Output
Return the agreed VideoProcessingResult schema.

## Testing
Test valid, invalid, corrupt, blurry and short videos.
