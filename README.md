# RoomVision — V2

RoomVision accepts a room walkthrough video and produces an interactive,
dimensioned **rectangular** room model as a textured GLB mesh. Processing is
CPU-only: no GPU, no paid inference APIs, and no mandatory external AI models.

> **V2 focus:** the frontend now includes a standalone **GLB Prototype** page.
> You can immediately view the demo `/scene.glb`, upload a local `.glb`
> (file picker or drag/drop), or load a `.glb` URL through the existing
> Three.js / React Three Fiber viewer. The original video → reconstruction →
> calibration → GLB backend and all validation rules remain intact.

## What’s new in V2

- **Standalone GLB Prototype** (`frontend/src/components/GlbPrototypePage.tsx`)
  - Loads the demo `/scene.glb` by default.
  - Supports local `.glb` upload via file picker or drag/drop.
  - Reads local files as an `ArrayBuffer` and parses them directly with
    `GLTFLoader.parse(...)`, avoiding `fetch(blob:...)` issues.
  - Supports loading from a URL/path input.
  - Shows source name, file size, and measured bounds.
  - Rejects non-`.glb` and empty files with a visible error.
  - Uses the existing `ViewerPanel` loading/error/retry validation.
- **Bounds-aware viewer** (`frontend/src/components/ViewerPanel.tsx`)
  - Camera presets, lights, and dimension labels now use the loaded GLB’s
    actual `Box3` instead of assuming the room starts at `(0, 0, 0)`.
  - Supports both meshes and `THREE.Points` point clouds via
    `frontend/src/lib/gltfScene.ts`.
  - Keeps the original dark viewer, lighting, OrbitControls, Interior /
    Overview / Top-down presets, HUD, and validation states.
- **Cleanup**: removed the unused point-cloud viewer component and the cancelled
  headless-render scaffolding / Playwright dependency.
- **Colab GLB generator**: added `glbgenerationscript.ipynb` for generating a
  GLB from a room walkthrough using Depth Anything 3 on a Colab GPU.
- **Backend validation unchanged**: shared Pydantic schemas, measurement
  provenance, reference calibration, scene validation, API endpoints, and the
  original `frontend/src/App.tsx` are untouched.

> **Entry point note:** `frontend/src/main.tsx` currently mounts
> `GlbPrototypePage`. The full RoomVision application remains in
> `frontend/src/App.tsx`; restore the `App` import/render in `main.tsx` to run
> the full video/calibration workflow.

## V2 quick start

### Run the GLB Prototype (no backend required)

```bash
cd frontend
npm install
npm run dev
# open http://localhost:5173
```

Then:

1. The demo `/scene.glb` renders immediately.
2. Click **Choose .glb** or drag/drop a local `.glb`.
3. Or paste a URL such as `/scene.glb` and click **Load URL**.
4. Use **Interior**, **Overview**, and **Top-down** presets; drag to orbit,
   right-drag to pan, scroll to zoom.

The sample GLB lives at `frontend/public/scene.glb` and is still hardcoded as
the default demo value.

### Run the original full backend + frontend pipeline

```bash
# from repo root
make install
make dev
# backend:  http://localhost:8000
# frontend: http://localhost:5173
```

To use the full RoomVision UI instead of the GLB Prototype page, change
`frontend/src/main.tsx` back to import and render `<App />`.

### Generate a GLB with the Colab notebook (`HF_TOKEN` required)

`glbgenerationscript.ipynb` runs Depth Anything 3 on a Colab GPU and downloads
a zip containing the generated GLB. It imports the Hugging Face model, so set a
Hugging Face token before running the notebook:

```python
import os
os.environ["HF_TOKEN"] = "hf_..."   # or use Colab Secrets / huggingface-cli login
```

Steps:

1. Open `glbgenerationscript.ipynb` in Google Colab.
2. Select a GPU runtime (`Runtime → Change runtime type → T4 GPU`).
3. Add `HF_TOKEN` as a Colab secret, or set `os.environ["HF_TOKEN"]` in a cell.
4. Run the cells and upload your walkthrough video when prompted.
5. Download the resulting zip, extract `scene.glb`, then upload it in the GLB
   Prototype page or place it at `frontend/public/scene.glb`.

> The notebook uses `depth-anything/DA3NESTED-GIANT-LARGE-1.1`, which has a
> non-commercial license. Use a different checkpoint if you need commercial use.

---

The remainder of this document describes the original full RoomVision pipeline,
API, validation rules, and test coverage.

The backend runs video ingestion/extraction, 2D visual processing, CPU-only
sparse reconstruction (SfM), assisted reference calibration/estimation, and
Trimesh geometry/GLB export. The frontend provides upload, status polling,
frame and panorama inspection, two-point reference calibration, calibration in
feet, a Three.js / React Three Fiber viewer, a 2D floor plan, and GLB download.

- Internal units are **meters**; the UI displays and accepts **feet** using exactly `1 ft = 0.3048 m`.
- Coordinates: **X = width, Y = height, Z = length**, origin at the floor-level room corner.
- Measurement provenance is preserved: `vision_estimated`, `user_measured`, `user_corrected`.
- Rooms are rectangular (six surfaces: floor, ceiling, four walls) only.

## CPU requirements

- CPU-only. No GPU or CUDA required. No external model downloads or API keys.
- Python 3.11+ (verified with Python 3.12) with FFmpeg on `PATH` for local execution.
- Node.js 20+ only if you build/run the frontend locally (the Docker build uses Node 20).
- 64-bit Linux/macOS/Windows with standard Python/OpenCV wheels; a dual-core CPU
  is sufficient for short walkthrough clips. Processing time scales with video
  length, frame size, and SfM frame count. Very long/high-resolution videos need
  more time and disk space.
- Docker deployment uses `python:3.12-slim` + `ffmpeg` and `nginx:1.27-alpine`
  (CPU only).

## Quick start with Docker Compose

```bash
docker compose up --build
# open http://localhost:8080
```

> **V2 note:** the Docker frontend serves the same built Vite app, so it also
> opens on the GLB Prototype page while `frontend/src/main.tsx` renders
> `GlbPrototypePage`. Restore `<App />` in `main.tsx` and rebuild to serve the
> full video/calibration UI from Docker.

- The frontend container serves the built SPA on port `8080` (override with
  `ROOMVISION_PORT=18080 docker compose up --build`) and proxies `/api` to the
  backend container, so the browser uses same-origin API URLs.
- Room data is persisted in the named Docker volume `roomvision-storage`
  mounted at `/data` in the backend container (`STORAGE_DIR=/data`).
- Backend health check: `GET /api/health` through the proxy at
  `http://localhost:8080/api/health`.
- Stop with `docker compose down` (add `-v` to remove stored room data).

The Dockerfile defines two targets: `backend` (FastAPI + FFmpeg) and `frontend`
(Nginx static server + `/api` reverse proxy). The frontend is built in a Node 20
stage with `npm ci && npm run build`.

## Local setup (without Docker)

Prerequisites: Python 3.11+ (3.12 verified), `ffmpeg`, Node.js 20+.

```bash
# From the repo root
make install          # creates .venv, installs requirements.txt, runs npm install in frontend/

# Run backend + frontend together (Ctrl-C stops both)
make dev              # backend http://localhost:8000, frontend http://localhost:5173

# Or separately
make backend          # .venv/bin/uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
make frontend         # cd frontend && npm run dev (proxies /api -> localhost:8000)
```

Manual equivalent if not using `make`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cd frontend && npm ci && npm run dev
# in another terminal, from repo root:
.venv/bin/uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
```

Vite proxies `/api` to `http://localhost:8000` for both `dev` and `preview`
(`VITE_BACKEND_URL` overrides the proxy target). `VITE_API_BASE_URL` can point
the frontend at a direct API origin instead. Production frontend build:

```bash
cd frontend
npm run build
npm run preview       # http://localhost:4173, proxies /api
```

### Runtime environment variables (backend)

| Variable | Default | Purpose |
|---|---|---|
| `STORAGE_DIR` | `./storage` at repo root | Local room storage directory |
| `MAX_VIDEO_SIZE_MB` | `500` | Upload size limit |
| `FRAME_INTERVAL_S` | `1.0` | Frame sampling interval |
| `MAX_FRAME_WIDTH` | `1280` | Downscale width for extracted frames |
| `MAX_KEYFRAMES` | `24` | Maximum keyframes passed to vision/SfM |
| `ASSUMED_HORIZONTAL_FOV_DEG` | `65.0` | Approximate pinhole intrinsics assumption for SfM |
| `CORS_ORIGINS` | localhost:5173/4173 origins | Allowed dev origins (comma-separated) |

## Complete user workflow

1. **Upload** a video (`POST /api/rooms`, multipart field `video`). Supported
   extensions include `.mp4`, `.m4v`, `.mov`, `.avi`, `.mkv`, `.webm`,
   `.mpeg`, `.mpg` (see `SUPPORTED_VIDEO_EXTENSIONS` in the video service). Unsupported formats return
   `415`, empty/unreadable video is `422`/`failed`, oversized uploads `413`.
2. **Processing pipeline** runs in the background:
   `video` frame extraction/keyframe selection → `vision` 2D assets/panoramas →
   `reconstruction` CPU-only sparse SfM → room reaches `awaiting_calibration`.
   Vision and SfM failures are non-fatal; the room still reaches
   `awaiting_calibration` with explicit failed stages/warnings, and manual
   dimensions remain available. Corrupt/unusable video fails the room.
3. **Inspect** extracted frames and visual assets. `RoomDetail` includes
   `sparse_reconstruction` summary, `reference_calibration`, and `room_estimation`.
4. **Assisted reference calibration (optional)**: in the **Frames** tab pick a
   frame, click two pixel points, and enter the known distance in feet (converted
   to meters before sending). The UI calls
   `PUT /api/rooms/{room_id}/reference-calibration`. The backend matches the two
   endpoints against reconstructed points in that frame, computes one scale
   factor, and runs room estimation.
   - Invalid references (unknown frame, identical points, non-positive length,
     wrong source) return `422` and are not persisted.
   - If sparse reconstruction is unavailable the API returns `409 INVALID_STATE`.
   - If the reconstruction is available but geometry is ambiguous, the API
     returns `200` with `room_estimation.available = false` and a failed
     `estimation` stage (`ROOM_ESTIMATION_FAILED`); manual calibration still works.
   - Estimated dimensions are always `vision_estimated` and `verified = false`
     with plane-residual uncertainty. A single reference gives one scale factor;
     it never establishes all three dimensions and never satisfies calibration.
5. **User-confirmed dimensions**: in the **Calibrate** tab, review the estimate
   (if available) and confirm or edit width/length/height in feet. Estimated
   values cannot be submitted as-is; accepting an estimate requires explicit user
   confirmation (sources become `user_measured`/`user_corrected`). The UI converts
   to meters and calls `PUT /api/rooms/{room_id}/calibration`. All three
   dimensions must be user-confirmed; `vision_estimated` values are rejected.
   Saving calibration invalidates any previous scene.
6. **Generate scene/GLB**: `POST /api/rooms/{room_id}/scene` builds the
   rectangular six-surface mesh, writes `scene/room.glb`, reload-validates it,
   and moves the room to `ready`. The viewer loads `/api/rooms/{room_id}/glb`,
   and **Download GLB** downloads `room.glb`. The scene metadata includes a 2D
   floor plan derived from GLB bounds and provenance badges in feet.
7. **Download / inspect** the GLB via `GET /api/rooms/{room_id}/glb` and JSON
   state via `GET /api/rooms/{room_id}`. Re-running calibration/scene generation
   replaces the previous GLB; re-running reference calibration is allowed in
   `awaiting_calibration` or `ready`.

## API endpoints

Base path `/api`. All non-2xx responses use `{"error": {"code", "message", "details?"}}`.

| Method | Path | Request | Success | Main errors |
|---|---|---|---|---|
| `GET` | `/api/health` | — | `200 {"status":"ok"}` | — |
| `POST` | `/api/rooms` | multipart `video` | `201 RoomDetail` (background pipeline starts) | 415 `INVALID_VIDEO_FORMAT`, 413 `VIDEO_TOO_LARGE`, 422 `VIDEO_UNREADABLE`/`VALIDATION_ERROR` |
| `GET` | `/api/rooms/{room_id}` | — | `200 RoomDetail` | 404 `ROOM_NOT_FOUND` |
| `GET` | `/api/rooms/{room_id}/status` | — | `200 ProcessingState` | 404 `ROOM_NOT_FOUND` |
| `GET` | `/api/rooms/{room_id}/assets/{path}` | — | `200` file bytes | 404 `ASSET_NOT_FOUND` (rejects traversal and metadata files) |
| `PUT` | `/api/rooms/{room_id}/reference-calibration` | `ReferenceCalibration` (`frame_id`, `point_a`, `point_b`, `known_length_m`, `source`, optional `label`) | `200 RoomDetail` (reference saved, `room_estimation` populated; `available=false` is still 200) | 404 `ROOM_NOT_FOUND`, 409 `INVALID_STATE`, 422 `CALIBRATION_REQUIRED`/`VALIDATION_ERROR`/`INVALID_DIMENSIONS` (not persisted) |
| `PUT` | `/api/rooms/{room_id}/calibration` | `CalibrationRequest` (all three dimensions `user_measured`/`user_corrected`, meters) | `200 RoomDetail` (`awaiting_calibration`, previous scene invalidated) | 404, 409 `INVALID_STATE`, 422 `INVALID_DIMENSIONS`/`VALIDATION_ERROR` |
| `POST` | `/api/rooms/{room_id}/scene` | empty body | `200 RoomDetail` (`status=ready`) | 404, 409 `CALIBRATION_REQUIRED`/`INVALID_STATE`, 500 `SCENE_GENERATION_FAILED`/`GLB_EXPORT_FAILED` |
| `GET` | `/api/rooms/{room_id}/scene` | — | `200 RoomScene` | 404, 409 `INVALID_STATE` if not ready |
| `GET` | `/api/rooms/{room_id}/glb` | — | `200 model/gltf-binary` (`room.glb`) | 404, 409 `INVALID_STATE` if no scene |

Example reference-calibration request (`known_length_m` is always meters; e.g.
3 ft = 0.9144 m):

```json
{
  "frame_id": "frame_0001",
  "point_a": {"x_px": 220.0, "y_px": 340.0},
  "point_b": {"x_px": 900.0, "y_px": 180.0},
  "known_length_m": 0.9144,
  "source": "user_measured",
  "label": "door width"
}
```

Storage layout under `STORAGE_DIR/rooms/{room_id}/`: `room.json`, uploaded
`video.<ext>`, `frames/`, `vision/`, `sparse_reconstruction.json`,
`sparse_reconstruction_calibrated.json`, `room_estimation.json`,
`scene/room.glb`, optional `scene/textures/`.

## Demo instructions

### Live demo upload

1. Start the stack (`make dev`, or Docker Compose at `http://localhost:8080`).
2. Upload the included `roomtour.mp4` walkthrough in the UI, or via API:

   ```bash
   curl -F "video=@roomtour.mp4;type=video/mp4" http://localhost:8000/api/rooms
   ```

3. Wait for `status=awaiting_calibration`, inspect frames/visual assets, and
   enter user-confirmed room dimensions in feet in the Calibrate tab, then
   generate the GLB.
4. Expect **weak sparse reconstruction on the demo clip**: only a small subset
   of frames register, and room estimation typically returns
   `available=false` ("Ambiguous parallel plane support"). This is expected; use
   manual user-confirmed dimensions to generate the model.

### Demo mode (static artifacts, no backend mutations)

`VITE_USE_DEMO=true` loads actual generated artifacts from
`frontend/public/demo/` (synced from `storage/rooms/demo-room/`), with asset
URLs rewritten to `/demo/...`. Upload, calibration persistence, reference
calibration submission, and scene regeneration are disabled/read-only in demo
mode and labeled honestly in the UI.

```bash
cd frontend
npm run sync-demo      # refresh public/demo from ../storage/rooms/demo-room
VITE_USE_DEMO=true npm run dev
```

## Testing

From the repo root:

```bash
# Backend unit/service/API tests (backend/tests — not modified by QA)
.venv/bin/python -m pytest backend/tests -q

# End-to-end API integration tests (temporary local storage, no running server)
.venv/bin/python -m pytest integration_tests -q

# Frontend
cd frontend
npm run typecheck
npm test                # runs sync-demo then Vitest
npm run build

# Docker (build + smoke)
docker compose up --build -d
curl http://localhost:8080/api/health
docker compose down -v
```

### Integration test coverage (`integration_tests/`)

`integration_tests/test_api_e2e.py` uses FastAPI `TestClient` against temporary
storage and covers:

- Upload validation (bad extension/content type, empty file, oversized file).
- Real generated short-video upload → video/frame extraction → vision → sparse
  SfM → `awaiting_calibration`; frame asset serving; traversal rejection.
- Corrupt video failure and mutation blocking.
- Non-fatal vision failure and non-fatal sparse reconstruction failure (SfM
  failure blocks reference calibration with `409 INVALID_STATE`, manual path
  still works).
- Manual calibration validation (`INVALID_DIMENSIONS`, `vision_estimated`
  rejection), feet→meters conversion, scene generation, GLB byte header/size,
  Trimesh reload with exact bounds and six named surfaces, recalibration
  invalidation.
- Reference calibration with a deterministic synthetic reconstruction seeded
  into temporary room storage: unverified `vision_estimated` estimate, scale
  calibration persisted, estimation stage completed, scene still requires manual
  calibration; invalid references rejected and previous reference preserved;
  missing/unavailable reconstruction `409`; ambiguous geometry `200` with
  `available=false` and manual fallback; failed-room rejection.
- CORS preflight for local Vite origin.

### Recorded verification results

Results from the original QA session and V2 GLB Prototype verification (Dec 2026):

- Backend unit/integration tests: `.venv/bin/python -m pytest backend/tests -q` → **226 passed, 1 warning**.
- QA integration tests: `.venv/bin/python -m pytest integration_tests -q` → **12 passed, 1 warning** (Starlette `TestClient` httpx deprecation warning).
- Frontend V2 (in `frontend/`): `npm run typecheck` passed; `npx vitest run --reporter=dot` → **54 passed (11 test files)**; `npm run build` passed (Vite chunk-size warning only).
- V2 GLB loading check: `GLTFLoader.parse(...)` succeeded for `frontend/public/demo/room.glb` and `frontend/public/scene.glb` (sample point cloud).
- Docker: `docker compose build` succeeded for both targets (CPU-only);
  `ROOMVISION_PORT=18080 docker compose up -d` reached backend healthy and served
  the SPA + `/api/health` through the Nginx proxy; an end-to-end smoke test
  through `http://localhost:18080` uploaded a generated AVI, reached
  `awaiting_calibration`, fetched a frame asset, saved calibration, generated a
  scene, downloaded the GLB (`model/gltf-binary`), and reloaded it with Trimesh
  (bounds `[0,0,0]`–`[3.0, 2.5, 4.0]`, six surfaces). The `roomvision-storage`
  volume contained the persisted room and `scene/room.glb`.

## Known limitations

- **Rectangular rooms only**: six surfaces with no wall thickness, openings,
  doors, windows, or arbitrary geometry.
- **Weak SfM on the demo walkthrough**: only a small fraction of frames register
  and point clouds are noisy/unstructured; SfM is unscaled and not metric until
  a user reference is applied. Do not treat raw SfM as metric-verified.
- **Plane/room estimation may be unavailable**: ambiguous parallel plane support
  or limited poses can make `room_estimation.available=false`; the API reports
  this honestly and manual user-confirmed dimensions remain available.
- **A single reference does not auto-establish all dimensions**: it produces one
  scale factor and an unverified `vision_estimated` estimate with uncertainty.
  All three dimensions still require explicit user confirmation before scene
  generation; estimates never satisfy the calibration requirement.
- **Wall texturing status**: the GLB is always exported with the six named
  surfaces and neutral fallback materials (`TEXTURE_FALLBACK_USED` semantics).
  Vision currently emits wall candidates with `wall=null`; the geometry service
  only applies candidates with an explicit matching `WallId`, so photographic
  wall textures are effectively not applied on real outputs (including the demo
  room). Wall orientation/axis evidence is too weak to enable trustworthy
  automatic wall assignment.
- **Processing model**: background jobs use FastAPI `BackgroundTasks` with
  in-process room locks; there is no durable job queue. Run a single uvicorn
  worker as configured; concurrent multi-worker deployment is not supported.
- **CPU/model assumptions**: SfM uses approximate FOV-based pinhole intrinsics
  (`ASSUMED_HORIZONTAL_FOV_DEG`, default 65°) without camera calibration.
- **Frontend verification**: viewer functionality is verified by build, unit
  tests, and live API/Docker smoke tests; automated browser screenshot/WebGL
  rendering tests are not included.
- **Demo mode is read-only** for backend mutations and requires synced static
  artifacts (`npm run sync-demo`); reference-based estimation requires the live
  backend.
- **Single-process storage**: local filesystem only; Docker persistence relies
  on the `roomvision-storage` volume.
