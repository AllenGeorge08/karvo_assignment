# RoomVision Frontend

React + TypeScript + Vite dashboard for RoomVision: video upload UI, processing
status, frame inspection, assisted calibration in feet, two-point reference
calibration, a Three.js / React Three Fiber / Drei GLB room viewer, a 2D floor
plan, optional panorama and GLB download.

## Live backend (default)

The FastAPI HTTP API implemented in `../backend/app/main.py` is the default
data source. `src/api/index.ts` selects `HttpRoomApi` with an empty base URL so
the browser uses same-origin API-relative URLs (`/api/...`). Vite proxies `/api`
to the backend for both `dev` and `preview`.

The live workflow is:

1. `POST /api/rooms` uploads the selected video as multipart field `video`.
2. The UI polls `GET /api/rooms/{room_id}` until processing reaches
   `awaiting_calibration` (or `failed`) and displays backend stages/warnings.
3. Frame and panorama images and scene textures use the API-relative URLs
   returned by the backend (`/api/rooms/{id}/assets/...`).
4. In the Calibrate tab, enter user-confirmed width/length/height in feet and
   click **Save calibration & generate GLB**. The UI sends
   `PUT /api/rooms/{room_id}/calibration` then
   `POST /api/rooms/{room_id}/scene`.
5. The ready `RoomDetail.scene` provides the live GLB URL
   (`/api/rooms/{room_id}/glb`), which the viewer loads and the header's
   **Download GLB** action fetches. Backend error envelopes
   (`{error:{code,message,details?}}`) are surfaced and, after a scene
   generation failure, the room is refreshed so its failed status is shown.

### Run backend + frontend

From the repository root, start the backend:

```bash
uvicorn app.main:app --app-dir backend --port 8000
```

In another terminal:

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173, proxies /api -> http://localhost:8000
```

Environment overrides (dev/preview/build time):

- `VITE_BACKEND_URL` — proxy target for `/api` (default `http://localhost:8000`).
- `VITE_API_BASE_URL` — direct API base URL (for example
  `http://localhost:8000`) when not using the same-origin proxy; non-empty
  values are prefixed to every returned asset and GLB URL.
- `VITE_USE_DEMO=true` — explicit opt-in to demo mode instead of the live API.

Production build and preview:

```bash
npm run build
npm run preview    # http://localhost:4173, also proxies /api
```

Type check and tests:

```bash
npm run typecheck
npm test
```

## Demo mode (explicit opt-in)

`VITE_USE_DEMO=true` switches `createRoomAdapter()` to `DemoAdapter`, which
loads the actual generated artifacts from `/demo/...` (static files synced from
`storage/rooms/demo-room/`). It rewrites asset URLs to `/demo/...`, derives
pipeline stages from the actual artifacts, and never invents dimensions or
success states. Upload, calibration persistence and scene regeneration
mutations throw `BackendUnavailableError` in demo mode; the UI labels these
honestly and treats manual calibration and reference calibration as validated
local drafts.

```bash
VITE_USE_DEMO=true npm run dev
```

Refresh demo assets after backend demo-room artifacts change:

```bash
npm run sync-demo
```

This copies `room_scene.json`, `scene/room.glb` (also as `room.glb` for the
`/demo/room.glb` viewer/export URL), `frames/`, `video_processing_result.json`,
`visual_assets.json`, and optional `room_estimation.json` /
`sparse_reconstruction.json` plus `vision/` from
`../storage/rooms/demo-room/`. `npm test` also runs the sync first.

## Frontend structure

```
frontend/
├── scripts/sync-demo-assets.mjs   # copies generated demo-room artifacts
├── public/demo/                   # synced actual demo artifacts
└── src/
    ├── api/                       # contracts, errors, DemoAdapter, HttpRoomApi
    ├── lib/                       # units (1 ft = 0.3048 m), calibration, scene helpers
    ├── components/                # Header, UploadPanel, PipelinePanel, ViewerPanel,
    │                              # DimensionStrip, FloorPlan, CalibrationPanel,
    │                              # FrameInspector, ReferenceCalibrationPanel, PanoramaPanel
    ├── test/                      # Vitest + Testing Library tests
    ├── App.tsx
    └── styles.css
```

## Viewer notes

- Loads the live `/api/rooms/{id}/glb` (or `/demo/room.glb` in demo mode) via
  `GLTFLoader` and handles load failures with an explicit error state and retry.
- Materials are cloned as double-sided so interior wall surfaces are visible
  from inside; missing texture maps fall back to neutral per-surface colors and
  the scene's own fallback materials are preserved.
- Camera presets: **Interior** (eye-height view inside the room), **Overview**
  (outside orbit) and **Top-down** (ceiling hidden by default, toggleable).
- OrbitControls supports drag-orbit, right-drag pan and wheel zoom.
- Dimension labels and the floor plan derive from measured GLB bounds; the
  dimension strip shows provenance badges from the generated scene metadata.
- Panorama is optional and rendered separately from the 3D viewer.

## Calibration notes

- All API values are meters; the UI displays/inputs feet and converts with
  exactly `1 ft = 0.3048 m`.
- Manual width/length/height edits build a `CalibrationRequest` draft
  (`user_measured` / `user_corrected`). `vision_estimated` values are displayed
  distinctly and cannot be submitted as confirmed calibration.
- Two-point reference selection builds the shared `ReferenceCalibration`
  contract (`frame_id`, `point_a`, `point_b`, `known_length_m`, `source`,
  `label`). Because no estimation API is connected, no room estimate is
  generated from it; the UI states this explicitly.

## Known limitations

- `ReferenceCalibration` has no HTTP endpoint in the current API table; the
  validated contract payload is shown as a local draft only, and reference-based
  dimension estimation remains local/not connected.
- Demo assets must be re-synced (`npm run sync-demo`) after backend artifacts
  change; an un-synced checkout shows an explicit error.
- The WebGL viewer was verified by build, unit tests and static asset serving,
  not by an automated browser screenshot/WebGL rendering test.
