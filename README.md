# RoomVision

RoomVision is a browser-based 3D viewer for `.glb` room models.

You can:

- View the included demo model at `/scene.glb`.
- Upload a local `.glb` file.
- Drag and drop a `.glb` file.
- Load a `.glb` from a URL.
- Generate a new room `.glb` with the included Colab notebook.

## Architecture

### Frontend

The app is built with React, TypeScript, and Vite. The 3D viewer uses Three.js
through React Three Fiber.

Main files:

- `frontend/src/main.tsx` — starts the app and opens the GLB viewer page.
- `frontend/src/components/GlbPrototypePage.tsx` — handles the demo model,
  local `.glb` upload, drag/drop, URL loading, file validation, and file
  metadata.
- `frontend/src/components/ViewerPanel.tsx` — displays the 3D scene with
  lighting, orbit controls, camera presets, loading/error states, and automatic
  framing.
- `frontend/src/lib/gltfScene.ts` — reads the loaded `.glb` scene, prepares
  materials, and calculates the model bounds.
- `frontend/public/scene.glb` — demo model served at `/scene.glb`.

### GLB loading flow

```text
local .glb file / URL / demo scene.glb
  -> load in the browser
  -> prepare mesh or point-cloud scene
  -> calculate model bounds
  -> position camera and lights
  -> render in 3D
```

### GLB generation flow

```text
Google Colab
  -> install Depth Anything 3
  -> load model using HF_TOKEN
  -> upload walkthrough video
  -> generate model
  -> download zip containing scene.glb
```

## Setup

From the repo root, install both backend and frontend dependencies:

```bash
make install
```

Manual frontend-only setup:

```bash
cd frontend
npm install
```

## Run with Make

From the repo root, start the backend and frontend together:

```bash
make dev
```

- Frontend: `http://localhost:5173`
- Backend: `http://localhost:8000`

Press `Ctrl-C` to stop both. Other Make targets:

```bash
make backend        # backend only
make frontend       # frontend only
make test           # backend, integration, and frontend tests
make build          # build frontend
```

## Run the viewer directly

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173`.

The demo model `/scene.glb` loads automatically.

### Viewer controls

- **Interior**, **Overview**, and **Top-down** camera presets
- Drag to orbit
- Right-drag to pan
- Scroll to zoom

## Create a GLB

Use `glbgenerationscript.ipynb` in Google Colab.

1. Open `glbgenerationscript.ipynb` in Google Colab.
2. Select a GPU runtime: **Runtime → Change runtime type → T4 GPU**.
3. Add your Hugging Face token. The notebook downloads a model from Hugging
   Face and needs `HF_TOKEN`.

   Recommended: add `HF_TOKEN` as a Colab secret.

   Or set it in a notebook cell:

   ```python
   import os
   os.environ["HF_TOKEN"] = "hf_..."
   ```

4. Run the notebook cells.
5. Upload your walkthrough video when prompted.
6. Wait for processing to finish.
7. Download the output zip and extract `scene.glb`.

The notebook uses `depth-anything/DA3NESTED-GIANT-LARGE-1.1`, which has a
non-commercial license.

### How the notebook makes the GLB

The notebook does **not** build walls or a solid room mesh. It makes a colored
point cloud.

1. It splits the video into equal parts and keeps the sharpest frame from each
   part.
2. It asks Depth Anything 3 to estimate how far away each pixel is, how much to
   trust that estimate, and where the camera was pointing.
3. For each trusted pixel, it starts a line out from the camera through that
   pixel, stops the line at the estimated distance, and places a point there.
4. The point keeps the original pixel color.
5. All points are placed into one shared 3D scene and rotated so the model is
   upright.
6. If there are too many points, it randomly keeps a fixed maximum number. The
   notebook keeps up to 1,500,000 points.
7. The result is saved as `scene.glb`.

What this means in practice:

- The GLB is made of many colored dots, not flat wall surfaces.
- Walls, floor, ceiling, and objects are not labeled separately.
- Overlapping video frames can produce overlapping points.
- The output can be opened and viewed, but it is not a measured or cleaned room
  model.

## Upload a GLB

1. Start the viewer:

   ```bash
   cd frontend
   npm run dev
   ```

2. Open `http://localhost:5173`.
3. Upload a model in one of these ways:
   - Click **Choose .glb** and select a file.
   - Drag and drop a `.glb` file onto the viewer.
   - Enter a URL/path such as `/scene.glb` and click **Load URL**.
4. The model loads and the camera frames it automatically.

If your generated file is inside a zip, extract `scene.glb` first, then upload
that file.

## Tests

```bash
cd frontend
npm run typecheck
npx vitest run --reporter=dot
npm run build
```
