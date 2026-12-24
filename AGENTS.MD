
# RoomVision — Project Instructions

## Project Objective

Build a CPU-compatible application that accepts a room walkthrough
video and produces an interactive, dimensioned rectangular room model.

## Frozen Architecture

- Backend: Python + FastAPI
- Video: FFmpeg + OpenCV
- Geometry: NumPy + Trimesh
- Frontend: React + TypeScript
- Viewer: Three.js + React Three Fiber + Drei
- Export: GLB
- Storage: Local filesystem
- Deployment: Docker Compose

## Product Constraints

- Rectangular rooms only.
- Textured 3D mesh as primary representation.
- Assisted measurement calibration.
- Meters internally, feet in the UI.
- No mandatory GPU.
- No paid inference APIs.
- No mandatory external AI models.

## Shared Contracts

All schemas live in backend/app/schemas/.

Agents must import and reuse existing Pydantic models.

Never independently redefine shared API contracts.

## Coordinate Convention

- X = width
- Y = height
- Z = length
- Origin = floor-level room corner
- Internal units = meters

## Measurement Integrity

Every measurement must preserve its source:
- vision_estimated
- user_measured
- user_corrected

Never invent measurements or confidence scores.

A single reference measurement does not automatically
establish all room dimensions.

## File Ownership

- video agent: video processing services
- vision agent: visual reconstruction service
- geometry agent: geometry, calibration and scene generation
- frontend agent: frontend/**
- QA agent: integration_tests, Docker and README
- lead agent: shared schemas, API orchestration and integration

Do not edit another agent's files without coordination.

## Engineering Rules

- Prefer simple, modular implementations.
- Type all public inte
rfaces.
- Handle failures explicitly.
- Avoid unnecessary dependencies.
- Avoid overengineering.
- Keep CPU usage reasonable.
- Write tests for critical functionality.

## Integration Rules

- Commit or report completed changes frequently.
- Do not overwrite another agent's work.
- Do not change shared schemas without approval.
- Run relevant tests before declaring completion.
- Report known limitations honestly.

## Definition of Done

The application must support:

1. Video upload.
2. Frame extraction.
3. Visual processing.
4. Assisted room calibration.
5. Dimensioned rectangular mesh generation.
6. GLB export.
7. Interactive Three.js viewing.
8. Dimension display in feet.
9. Local execution using documented instructions.
