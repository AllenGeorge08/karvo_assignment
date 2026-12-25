# RoomVision Handoff

## Current State (Dec 25 2026)

The HTTP API now wires the full assisted pipeline:
`video -> vision -> sparse SfM (reconstruction) -> awaiting_calibration -> optional reference calibration/estimation -> user-confirmed calibration -> scene/GLB`.

Before working, read `AGENTS.MD`, `architecture.md`, and shared schemas under
`backend/app/schemas/`. Shared schemas are lead-owned.

## Frozen Architecture / Constraints

- CPU-only; no GPU, paid APIs, or mandatory external model downloads.
- Rectangular rooms only (six surfaces: floor, ceiling, four walls).
- Textured GLB primary representation with neutral fallback materials.
- Assisted measurement calibration only; never fabricate dimensions or confidence.
- Internal units are meters; UI uses feet (`1 ft = 0.3048 m`).
- Local filesystem storage; Docker Compose available.
- Coordinates: X = width, Y = height, Z = length; origin at floor-level corner.
- Provenance preserved: `vision_estimated`, `user_measured`, `user_corrected`.
- Never claim tests passed without running them.

## Implemented

### Backend

- `backend/app/orchestrator.py`: runs video, vision, then CPU sparse SfM via
  `reconstruct_sparse_scene`; persists `sparse_reconstruction.json` and
  `SparseReconstructionSummary` on `RoomDetail`. Vision/SfM failures are
  non-fatal.
- Shared contracts updated in `backend/app/schemas/`:
  - `StageName` adds `reconstruction`, `estimation`.
  - `ErrorCode` adds `RECONSTRUCTION_FAILED`, `REFERENCE_CALIBRATION_FAILED`,
    `ROOM_ESTIMATION_FAILED`.
  - `SparseReconstructionSummary` added for compact room state.
  - `RoomDetail` adds `sparse_reconstruction`, `reference_calibration`,
    `room_estimation`.
- New endpoint: `PUT /api/rooms/{room_id}/reference-calibration`
  - Accepts `ReferenceCalibration` (meters; source `user_measured`/`user_corrected`).
  - Validates reference against reconstructed observations; invalid reference is
    rejected (422) and never persisted.
  - Persists `sparse_reconstruction_calibrated.json`, `room_estimation.json`,
    and updates `RoomDetail`.
  - If geometry is ambiguous, returns 200 with `room_estimation.available=false`
    and failed `estimation` stage; manual calibration still works.
  - Unavailable reconstruction returns 409 `INVALID_STATE`.
- `ASSUMED_HORIZONTAL_FOV_DEG` config (default 65.0) passed to SfM.

### Frontend

- `ReferenceCalibrationPanel` submits reference calibration to backend, displays
  persisted reference/estimate in feet, uncertainty, explicit unverified
  `vision_estimated` labeling, and has explicit apply-to-calibration action.
- Applying an estimate seeds calibration form as `user_corrected`; user still
  must confirm/save via `PUT /calibration`; estimates never satisfy calibration.
- `PipelinePanel` shows reconstruction/estimation stages.
- Both live and demo adapters implement contract; demo mode refuses reference
  mutations honestly (no fabricated persistence).
- Types mirror backend contracts (`SparseReconstructionSummary`, new stages,
  `room_estimation`, `reference_calibration`).

### Infrastructure / Release

- `Makefile`: `install`, `backend`, `frontend`, `dev` (both processes with
  cleanup), `test`, `test-backend`, `test-integration`, `test-frontend`,
  `build`, `docker-up`, `docker-down`, `clean`.
- `Dockerfile` multi-target: backend (python:3.12-slim + ffmpeg) and frontend
  (Node 20 build + Nginx with `/api` proxy/SPA fallback).
- `docker-compose.yml`: backend + frontend, healthcheck, persistent
  `roomvision-storage` volume, port `${ROOMVISION_PORT:-8080}`.
- `.dockerignore`.
- `README.md`: setup, Docker, API table, workflow, demo, tests, limitations.
- `integration_tests/`: 12 end-to-end API tests using TestClient + temp storage,
  including real generated video, GLB reload, deterministic synthetic SfM
  reference/estimation flows and failure states.

## Verification Run

From repo root:

```bash
.venv/bin/python -m pytest backend/tests -q
# 226 passed, 1 warning

.venv/bin/python -m pytest integration_tests -q
# 12 passed, 1 warning

.venv/bin/python -m pytest backend/tests integration_tests -q
# 238 passed, 1 warning

cd frontend
npm run typecheck   # passed
npm test            # 9 files, 47 tests passed
npm run build       # passed (Vite chunk-size warning only)
```

Docker (verified by QA subagent):
- `docker compose -p roomvision-qa build` succeeded for both targets.
- Stack on `ROOMVISION_PORT=18080` reached backend healthy; SPA and `/api/health`
  served through Nginx proxy; end-to-end upload -> awaiting_calibration -> frame
  asset -> calibration -> scene -> GLB download -> Trimesh reload succeeded
  (bounds `[0,0,0]`–`[3.0, 2.5, 4.0]`, six surfaces); named volume persisted
  `scene/room.glb`; stack/volume cleaned up.

## Remaining Gaps / Notes

1. **Demo SfM quality is weak** — `storage/rooms/demo-room/sparse_reconstruction.json`
   registers only 3/21 frames; room estimation fails with
   `Ambiguous parallel plane support`. Expected; manual dimensions required.
2. **Wall texturing remains neutral fallback** — wall candidates have `wall=null`;
   no trusted orientation/pose assignment yet. Do not enable automatic assignment
   until pose coverage and Manhattan frame evidence improve.
3. **Background processing** uses FastAPI `BackgroundTasks` + in-process locks;
   single Uvicorn worker only (documented).
4. **Approximate intrinsics** — SfM uses assumed horizontal FOV, no camera
   calibration.
5. **Demo mode is read-only** and needs `npm run sync-demo`.
6. No git commit made unless explicitly requested.

## How to Run

```bash
make dev            # backend :8000 + frontend :5173
make test           # backend + integration + frontend
make build          # frontend production build
make docker-up      # Docker Compose at http://localhost:8080
```

Demo mode: `cd frontend && npm run sync-demo && VITE_USE_DEMO=true npm run dev`.
