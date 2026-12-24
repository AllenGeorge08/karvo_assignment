
---
name: visual-reconstruction
description: OpenCV feature matching, panorama stitching, image alignment, wall-frame association and visual asset generation.
---

# Visual Reconstruction Skill

## Objective
Generate useful visual representations of a room from extracted frames.

## Stack
- OpenCV
- SIFT / ORB
- Feature matching
- Homography estimation
- OpenCV Stitcher

## Implementation rules
1. Consume selected frames from the video pipeline.
2. Detect image features.
3. Match features across overlapping frames.
4. Attempt panorama stitching.
5. Validate stitching output.
6. Extract candidate wall images.
7. Preserve source frame references.
8. Report failures and warnings explicitly.

## Engineering constraints
- CPU-only.
- Do not assume all frames overlap.
- Do not invent wall orientation.
- Do not block geometry generation if stitching fails.
- A panorama is not a metrically accurate 3D reconstruction.

## Output
Return the agreed VisualAssets schema.

## Testing
Test successful stitching, insufficient overlap,
low-texture scenes and stitching failures.
