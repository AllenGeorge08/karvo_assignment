import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { Html, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import type { RoomDimensions } from '../api/types';
import type { DimensionDraftPreview } from '../lib/calibration';
import { processGltfScene } from '../lib/gltfScene';
import {
  computePreviewScale,
  resolveDisplayBounds,
  type SceneBounds,
} from '../lib/scene';
import { formatFeet } from '../lib/units';
import { ErrorBoundary } from './ErrorBoundary';

type PresetName = 'interior' | 'exterior' | 'top';

function applyCeilingVisibility(object: THREE.Object3D, hideCeiling: boolean): void {
  object.traverse((child) => {
    const mesh = child as THREE.Mesh;
    const materialName =
      mesh.isMesh && mesh.material
        ? Array.isArray(mesh.material)
          ? mesh.material.map((m) => m.name).join(' ')
          : mesh.material.name
        : '';
    const name = `${child.name} ${materialName}`.toLowerCase();
    if (name.includes('ceiling')) {
      child.visible = !hideCeiling;
    }
  });
}

interface CameraRigProps {
  box: THREE.Box3;
  preset: { name: PresetName; nonce: number };
}

function CameraRig({ box, preset }: CameraRigProps) {
  const { camera, size } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const center = useMemo(() => box.getCenter(new THREE.Vector3()), [box]);
  const boxSize = useMemo(() => box.getSize(new THREE.Vector3()), [box]);
  const radius = useMemo(
    () => Math.max(box.getBoundingSphere(new THREE.Sphere()).radius, 1e-3),
    [box],
  );
  const aspect = size.width / Math.max(size.height, 1);

  const placement = useMemo(() => {
    const halfV = THREE.MathUtils.degToRad(65) / 2;
    const safeAspect = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
    const halfH = Math.atan(Math.tan(halfV) * safeAspect);
    const fitDistance = radius / Math.sin(Math.max(Math.min(halfV, halfH), 1e-3));
    const distance = fitDistance * 1.18;
    const up = new THREE.Vector3(0, 1, 0);
    let position: THREE.Vector3;

    if (preset.name === 'interior') {
      // Eye-height viewpoint inside the room, near the z_min side, looking
      // down the length of the room.
      const eyeY = box.min.y + Math.min(boxSize.y * 0.68, Math.max(boxSize.y * 0.5, 1.5));
      position = new THREE.Vector3(center.x, eyeY, box.min.z + boxSize.z * 0.1);
    } else if (preset.name === 'top') {
      // Point the camera up vector at -Z so the top-down view is not degenerate.
      up.set(0, 0, -1);
      position = center.clone().add(new THREE.Vector3(0, distance, 0.01));
    } else {
      const direction = new THREE.Vector3(1.25, 0.9, 1.1).normalize();
      position = center.clone().add(direction.multiplyScalar(distance));
    }

    return {
      position,
      up,
      near: Math.max(radius * 0.001, 0.05),
      far: Math.max(radius * 200, distance * 20, 100),
      distance,
    };
  }, [box, boxSize, center, radius, preset.name, preset.nonce, aspect]);

  useEffect(() => {
    camera.position.copy(placement.position);
    camera.up.copy(placement.up);
    camera.near = placement.near;
    camera.far = placement.far;
    if ((camera as THREE.PerspectiveCamera).isPerspectiveCamera) {
      const perspective = camera as THREE.PerspectiveCamera;
      perspective.fov = 65;
      perspective.aspect = aspect;
      perspective.updateProjectionMatrix();
    }
    if (controlsRef.current) {
      controlsRef.current.target.copy(center);
      controlsRef.current.update();
    } else {
      camera.lookAt(center);
    }
  }, [camera, center, placement, aspect]);

  const maxDistance = Math.max(radius * 30, placement.distance * 4, 10);
  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.09}
      enablePan
      screenSpacePanning
      minDistance={Math.max(radius * 0.01, 0.05)}
      maxDistance={maxDistance}
      maxPolarAngle={Math.PI}
      target={[center.x, center.y, center.z]}
    />
  );
}

function DimensionLabels({ box }: { box: THREE.Box3 }) {
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  const offset = Math.max(0.12, Math.min(0.3, Math.max(size.x, size.z) * 0.04));
  return (
    <>
      <Html
        position={[center.x, box.min.y + 0.04, box.min.z - offset]}
        center
        zIndexRange={[20, 0]}
        style={{ pointerEvents: 'none' }}
      >
        <div className="scene-label">W {formatFeet(size.x)}</div>
      </Html>
      <Html
        position={[box.min.x - offset, box.min.y + 0.04, center.z]}
        center
        zIndexRange={[20, 0]}
        style={{ pointerEvents: 'none' }}
      >
        <div className="scene-label">L {formatFeet(size.z)}</div>
      </Html>
      <Html
        position={[box.max.x + offset, center.y, box.min.z]}
        center
        zIndexRange={[20, 0]}
        style={{ pointerEvents: 'none' }}
      >
        <div className="scene-label">H {formatFeet(size.y)}</div>
      </Html>
    </>
  );
}

interface ViewerPanelProps {
  glbUrl: string | null;
  glbBuffer?: ArrayBuffer | null;
  sceneDimensions: RoomDimensions | null;
  glbSizeBytes?: number;
  draftPreview?: DimensionDraftPreview | null;
  onBoundsMeasured: (bounds: SceneBounds | null) => void;
}

export function ViewerPanel({
  glbUrl,
  glbBuffer = null,
  sceneDimensions,
  glbSizeBytes,
  draftPreview = null,
  onBoundsMeasured,
}: ViewerPanelProps) {
  const hasGlbSource = Boolean(glbUrl || glbBuffer);
  const [gltfScene, setGltfScene] = useState<THREE.Group | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [retryKey, setRetryKey] = useState(0);
  const [preset, setPreset] = useState<{ name: PresetName; nonce: number }>({
    name: 'interior',
    nonce: 0,
  });
  const [showLabels, setShowLabels] = useState(true);
  const [hideCeiling, setHideCeiling] = useState(false);
  const [measuredBounds, setMeasuredBounds] = useState<SceneBounds | null>(null);
  const [measuredBox, setMeasuredBox] = useState<THREE.Box3 | null>(null);

  const sceneFallbackBounds = useMemo<SceneBounds | null>(() => {
    if (!sceneDimensions) return null;
    return {
      widthM: sceneDimensions.width.value_m,
      heightM: sceneDimensions.height.value_m,
      lengthM: sceneDimensions.length.value_m,
    };
  }, [sceneDimensions]);

  useEffect(() => {
    if (!glbUrl && !glbBuffer) {
      setGltfScene(null);
      setLoading(false);
      setLoadError(null);
      setMeasuredBounds(null);
      setMeasuredBox(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setLoadError(null);
    setGltfScene(null);
    setMeasuredBounds(null);
    setMeasuredBox(null);
    onBoundsMeasured(null);

    const handleLoaded = (gltf: { scene: THREE.Group }) => {
      if (cancelled) return;
      try {
        const processed = processGltfScene(gltf.scene, { pointSize: 1.5 });
        setGltfScene(processed.object);
        setMeasuredBounds(processed.bounds);
        setMeasuredBox(processed.box);
        onBoundsMeasured(processed.bounds);
        setLoading(false);
      } catch (error) {
        setLoadError(error instanceof Error ? error.message : String(error));
        setLoading(false);
      }
    };

    const handleError = (error: unknown) => {
      if (cancelled) return;
      const message =
        error instanceof Error
          ? error.message
          : (error as { message?: string })?.message ??
            `Failed to load ${glbUrl ?? 'local .glb file'}`;
      setLoadError(message);
      setLoading(false);
      setGltfScene(null);
      setMeasuredBounds(null);
      setMeasuredBox(null);
      onBoundsMeasured(null);
    };

    const loader = new GLTFLoader();
    if (glbBuffer) {
      // Parse local uploads directly so they do not depend on fetch(blob:...).
      loader.parse(glbBuffer, '', handleLoaded, handleError);
    } else if (glbUrl) {
      loader.load(glbUrl, handleLoaded, undefined, handleError);
    }

    return () => {
      cancelled = true;
    };
  }, [glbUrl, glbBuffer, retryKey, onBoundsMeasured]);

  useEffect(() => {
    if (!gltfScene) return;
    applyCeilingVisibility(gltfScene, hideCeiling);
  }, [gltfScene, hideCeiling]);

  const preview = useMemo(
    () =>
      measuredBounds
        ? resolveDisplayBounds(measuredBounds, draftPreview)
        : { bounds: null, isDraft: false },
    [measuredBounds, draftPreview],
  );
  const activeBounds = preview.bounds ?? sceneFallbackBounds;
  const isDraftPreview = preview.isDraft && measuredBounds !== null;
  const meshScale = useMemo<[number, number, number]>(() => {
    if (!measuredBounds || !preview.bounds || !isDraftPreview) return [1, 1, 1];
    return computePreviewScale(measuredBounds, preview.bounds);
  }, [measuredBounds, preview.bounds, isDraftPreview]);
  const activeBox = useMemo<THREE.Box3 | null>(() => {
    if (!measuredBox) return null;
    if (!isDraftPreview || !preview.bounds) return measuredBox;
    const box = measuredBox.clone();
    const scale = new THREE.Vector3(...meshScale);
    box.min.multiply(scale);
    box.max.multiply(scale);
    return box;
  }, [measuredBox, isDraftPreview, preview.bounds, meshScale]);
  const activeBoxMetrics = useMemo(() => {
    if (!activeBox) return null;
    return {
      center: activeBox.getCenter(new THREE.Vector3()),
      size: activeBox.getSize(new THREE.Vector3()),
    };
  }, [activeBox]);

  const selectPreset = useCallback((name: PresetName) => {
    setPreset((previous) => ({ name, nonce: previous.nonce + 1 }));
    if (name === 'top') setHideCeiling(true);
    if (name === 'interior') setHideCeiling(false);
  }, []);

  const handleRetry = useCallback(() => {
    setRetryKey((value) => value + 1);
  }, []);

  return (
    <section className="panel viewer-panel" aria-label="3D room viewer">
      <div className="viewer-toolbar">
        <div className="viewer-toolbar-group">
          <span className="panel-title">3D room</span>
          <div className="segmented" role="group" aria-label="Camera presets">
            {(
              [
                ['interior', 'Interior'],
                ['exterior', 'Overview'],
                ['top', 'Top-down'],
              ] as const
            ).map(([name, label]) => (
              <button
                key={name}
                type="button"
                className={`segmented-button${preset.name === name ? ' segmented-button--active' : ''}`}
                onClick={() => selectPreset(name)}
                data-testid={`preset-${name}`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        <div className="viewer-toolbar-group">
          <label className="toggle">
            <input
              type="checkbox"
              checked={showLabels}
              onChange={(event) => setShowLabels(event.target.checked)}
            />
            <span>Dimensions</span>
          </label>
          <label className="toggle">
            <input
              type="checkbox"
              checked={hideCeiling}
              onChange={(event) => setHideCeiling(event.target.checked)}
            />
            <span>Hide ceiling</span>
          </label>
        </div>
      </div>

      <div className="viewer-canvas-wrap">
        {!hasGlbSource && (
          <div className="viewer-message">
            <div className="viewer-message-title">No GLB loaded</div>
            <div>Load a room to inspect its exported model.</div>
          </div>
        )}
        {hasGlbSource && loading && (
          <div className="viewer-message" role="status">
            <span className="spinner" />
            <div className="viewer-message-title">Loading GLB…</div>
            <code>{glbUrl ?? 'local .glb file'}</code>
          </div>
        )}
        {hasGlbSource && !loading && loadError && (
          <div className="viewer-message viewer-message--error" role="alert">
            <div className="viewer-message-title">Failed to load GLB</div>
            <div>{loadError}</div>
            <code>{glbUrl ?? 'local .glb file'}</code>
            <button type="button" className="btn btn--ghost" onClick={handleRetry}>
              Retry
            </button>
          </div>
        )}

        {hasGlbSource &&
          !loading &&
          !loadError &&
          gltfScene &&
          activeBounds &&
          activeBox &&
          activeBoxMetrics && (
          <ErrorBoundary
            resetKey={retryKey}
            fallback={(error, reset) => (
              <div className="viewer-message viewer-message--error" role="alert">
                <div className="viewer-message-title">Viewer error</div>
                <div>{error.message}</div>
                <button
                  type="button"
                  className="btn btn--ghost"
                  onClick={() => {
                    reset();
                    handleRetry();
                  }}
                >
                  Retry
                </button>
              </div>
            )}
          >
            <Canvas
              camera={{ fov: 65, near: 0.05, far: 500, position: [1.5, 1.5, 0.6] }}
              dpr={[1, 2]}
              gl={{ antialias: true }}
              data-testid="viewer-canvas"
            >
              <color attach="background" args={['#070b10']} />
              <ambientLight intensity={1.25} />
              <hemisphereLight args={['#f5f7fa', '#30363d', 1.0]} />
              <directionalLight
                position={[
                  activeBox.min.x + activeBoxMetrics.size.x * 1.4,
                  activeBox.min.y + activeBoxMetrics.size.y * 2.4,
                  activeBox.min.z + activeBoxMetrics.size.z * 1.3,
                ]}
                intensity={2.2}
              />
              <pointLight
                position={[
                  activeBoxMetrics.center.x,
                  activeBox.min.y + activeBoxMetrics.size.y * 0.8,
                  activeBoxMetrics.center.z,
                ]}
                intensity={20}
                distance={Math.max(activeBoxMetrics.size.x, activeBoxMetrics.size.z) * 3}
                decay={1.5}
              />
              {/* Draft edits rescale the already-loaded GLB for visual preview only. */}
              <group scale={meshScale}>
                <primitive object={gltfScene} />
              </group>
              {showLabels && <DimensionLabels box={activeBox} />}
              <CameraRig box={activeBox} preset={preset} />
            </Canvas>
          </ErrorBoundary>
        )}

        {activeBounds && !loadError && (
          <div className="viewer-hud" data-testid="viewer-hud">
            <div className="hud-row">
              <span className="hud-label">View</span>
              <span className="hud-value">{preset.name}</span>
            </div>
            <div className="hud-row">
              <span className="hud-label">{isDraftPreview ? 'Draft bounds' : 'Bounds'}</span>
              <span className="hud-value">
                {activeBounds
                  ? `${formatFeet(activeBounds.widthM)} × ${formatFeet(activeBounds.lengthM)} × ${formatFeet(activeBounds.heightM)}`
                  : 'pending GLB bounds'}
              </span>
            </div>
            {isDraftPreview && measuredBounds && (
              <div className="hud-row">
                <span className="hud-label">GLB bounds</span>
                <span className="hud-value">
                  {`${formatFeet(measuredBounds.widthM)} × ${formatFeet(measuredBounds.lengthM)} × ${formatFeet(measuredBounds.heightM)}`}
                </span>
              </div>
            )}
            {isDraftPreview && (
              <div className="hud-row" data-testid="viewer-draft-notice">
                <span className="hud-label">Preview</span>
                <span className="hud-value">draft values · GLB file unchanged</span>
              </div>
            )}
            {glbSizeBytes !== undefined && (
              <div className="hud-row">
                <span className="hud-label">GLB</span>
                <span className="hud-value">{glbSizeBytes} bytes</span>
              </div>
            )}
            <div className="hud-hint">Drag: orbit · Right-drag: pan · Scroll: zoom</div>
          </div>
        )}
      </div>
    </section>
  );
}
