import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { Html, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import type { RoomDimensions } from '../api/types';
import type { DimensionDraftPreview } from '../lib/calibration';
import {
  computePreviewScale,
  resolveDisplayBounds,
  type SceneBounds,
} from '../lib/scene';
import { formatFeet } from '../lib/units';
import { ErrorBoundary } from './ErrorBoundary';

type PresetName = 'interior' | 'exterior' | 'top';

interface ProcessedScene {
  object: THREE.Group;
  bounds: SceneBounds;
  texturedSurfaceCount: number;
  fallbackSurfaceCount: number;
  surfaceNames: string[];
}

function fallbackColor(name: string): string {
  const lower = name.toLowerCase();
  if (lower.includes('floor')) return '#8b8f96';
  if (lower.includes('ceiling')) return '#e6e6e1';
  if (lower.includes('wall')) return '#c7c7c1';
  return '#b0b4b8';
}

function isWhite(color: THREE.Color): boolean {
  return color.r > 0.999 && color.g > 0.999 && color.b > 0.999;
}

/**
 * Clone and prepare the loaded GLB: double-sided materials so interior
 * surfaces are visible, neutral fallbacks when no texture map is present.
 * Never constructs fake geometry.
 */
function processGltfScene(source: THREE.Group): ProcessedScene {
  const clone = source.clone(true);
  clone.updateMatrixWorld(true);

  let texturedSurfaceCount = 0;
  let fallbackSurfaceCount = 0;
  const surfaceNames: string[] = [];

  clone.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (!mesh.isMesh) return;
    surfaceNames.push(mesh.name || '(unnamed)');

    const prepare = (material: THREE.Material): THREE.Material => {
      const next = material.clone();
      next.side = THREE.DoubleSide;
      const standard = next as THREE.MeshStandardMaterial;
      if (standard.isMeshStandardMaterial) {
        const hasMap = Boolean(standard.map);
        if (hasMap) {
          texturedSurfaceCount += 1;
        } else {
          fallbackSurfaceCount += 1;
          if (!standard.color || isWhite(standard.color)) {
            standard.color = new THREE.Color(fallbackColor(`${mesh.name} ${standard.name}`));
          }
          standard.roughness = 1;
          standard.metalness = 0;
        }
        standard.needsUpdate = true;
      }
      return next;
    };

    mesh.material = Array.isArray(mesh.material)
      ? mesh.material.map(prepare)
      : prepare(mesh.material);
  });

  // Compute bounds ignoring visibility (so hiding the ceiling does not change
  // the room dimensions).
  const box = new THREE.Box3();
  clone.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry) return;
    if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
    if (mesh.geometry.boundingBox) {
      box.union(mesh.geometry.boundingBox.clone().applyMatrix4(mesh.matrixWorld));
    }
  });
  const size = box.isEmpty() ? new THREE.Vector3() : box.getSize(new THREE.Vector3());
  if (!(size.x > 0 && size.y > 0 && size.z > 0)) {
    throw new Error('Loaded GLB has no measurable 3D extent');
  }

  return {
    object: clone,
    bounds: { widthM: size.x, heightM: size.y, lengthM: size.z },
    texturedSurfaceCount,
    fallbackSurfaceCount,
    surfaceNames,
  };
}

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
  bounds: SceneBounds;
  preset: { name: PresetName; nonce: number };
}

function CameraRig({ bounds, preset }: CameraRigProps) {
  const { camera } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const { widthM: w, heightM: h, lengthM: l } = bounds;

  useEffect(() => {
    const center = new THREE.Vector3(w / 2, h / 2, l / 2);
    let position: THREE.Vector3;
    if (preset.name === 'interior') {
      // Eye-height viewpoint inside the room, near the z_min side, looking
      // down the length of the room.
      position = new THREE.Vector3(w * 0.5, Math.min(h * 0.68, Math.max(h * 0.5, 1.5)), l * 0.1);
    } else if (preset.name === 'top') {
      const span = Math.max(w, l, h);
      position = new THREE.Vector3(w / 2, span * 1.9 + h, l / 2 + 0.01);
    } else {
      position = new THREE.Vector3(w * 1.85, h * 2.1, l * 1.35);
    }
    camera.position.copy(position);
    camera.near = 0.05;
    camera.far = Math.max(w, l, h) * 30 + 50;
    if ((camera as THREE.PerspectiveCamera).isPerspectiveCamera) {
      const perspective = camera as THREE.PerspectiveCamera;
      perspective.fov = 65;
      perspective.updateProjectionMatrix();
    }
    if (controlsRef.current) {
      controlsRef.current.target.copy(center);
      controlsRef.current.update();
    } else {
      camera.lookAt(center);
    }
  }, [camera, w, h, l, preset.name, preset.nonce]);

  const maxDistance = Math.max(w, l, h) * 3.5;
  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.09}
      enablePan
      screenSpacePanning
      minDistance={0.15}
      maxDistance={maxDistance}
      maxPolarAngle={Math.PI}
      target={[w / 2, h / 2, l / 2]}
    />
  );
}

function DimensionLabels({ bounds }: { bounds: SceneBounds }) {
  const { widthM: w, heightM: h, lengthM: l } = bounds;
  const offset = Math.max(0.12, Math.min(0.3, Math.max(w, l) * 0.04));
  return (
    <>
      <Html
        position={[w / 2, 0.04, -offset]}
        center
        zIndexRange={[20, 0]}
        style={{ pointerEvents: 'none' }}
      >
        <div className="scene-label">W {formatFeet(w)}</div>
      </Html>
      <Html
        position={[-offset, 0.04, l / 2]}
        center
        zIndexRange={[20, 0]}
        style={{ pointerEvents: 'none' }}
      >
        <div className="scene-label">L {formatFeet(l)}</div>
      </Html>
      <Html
        position={[w + offset, h / 2, 0]}
        center
        zIndexRange={[20, 0]}
        style={{ pointerEvents: 'none' }}
      >
        <div className="scene-label">H {formatFeet(h)}</div>
      </Html>
    </>
  );
}

interface ViewerPanelProps {
  glbUrl: string | null;
  sceneDimensions: RoomDimensions | null;
  glbSizeBytes?: number;
  draftPreview?: DimensionDraftPreview | null;
  onBoundsMeasured: (bounds: SceneBounds | null) => void;
}

export function ViewerPanel({
  glbUrl,
  sceneDimensions,
  glbSizeBytes,
  draftPreview = null,
  onBoundsMeasured,
}: ViewerPanelProps) {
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

  const sceneFallbackBounds = useMemo<SceneBounds | null>(() => {
    if (!sceneDimensions) return null;
    return {
      widthM: sceneDimensions.width.value_m,
      heightM: sceneDimensions.height.value_m,
      lengthM: sceneDimensions.length.value_m,
    };
  }, [sceneDimensions]);

  useEffect(() => {
    if (!glbUrl) {
      setGltfScene(null);
      setLoading(false);
      setLoadError(null);
      setMeasuredBounds(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setLoadError(null);
    setGltfScene(null);
    setMeasuredBounds(null);
    onBoundsMeasured(null);

    const loader = new GLTFLoader();
    loader.load(
      glbUrl,
      (gltf) => {
        if (cancelled) return;
        try {
          const processed = processGltfScene(gltf.scene);
          setGltfScene(processed.object);
          setMeasuredBounds(processed.bounds);
          onBoundsMeasured(processed.bounds);
          setLoading(false);
        } catch (error) {
          setLoadError(error instanceof Error ? error.message : String(error));
          setLoading(false);
        }
      },
      undefined,
      (error) => {
        if (cancelled) return;
        const message =
          error instanceof Error
            ? error.message
            : (error as { message?: string })?.message ?? `Failed to load ${glbUrl}`;
        setLoadError(message);
        setLoading(false);
        setGltfScene(null);
        setMeasuredBounds(null);
        onBoundsMeasured(null);
      },
    );

    return () => {
      cancelled = true;
    };
  }, [glbUrl, retryKey, onBoundsMeasured]);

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
        {!glbUrl && (
          <div className="viewer-message">
            <div className="viewer-message-title">No GLB loaded</div>
            <div>Load a room to inspect its exported model.</div>
          </div>
        )}
        {glbUrl && loading && (
          <div className="viewer-message" role="status">
            <span className="spinner" />
            <div className="viewer-message-title">Loading GLB…</div>
            <code>{glbUrl}</code>
          </div>
        )}
        {glbUrl && !loading && loadError && (
          <div className="viewer-message viewer-message--error" role="alert">
            <div className="viewer-message-title">Failed to load GLB</div>
            <div>{loadError}</div>
            <code>{glbUrl}</code>
            <button type="button" className="btn btn--ghost" onClick={handleRetry}>
              Retry
            </button>
          </div>
        )}

        {glbUrl && !loading && !loadError && gltfScene && activeBounds && (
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
                position={[activeBounds.widthM * 1.4, activeBounds.heightM * 2.4, activeBounds.lengthM * 1.3]}
                intensity={2.2}
              />
              <pointLight
                position={[
                  activeBounds.widthM / 2,
                  activeBounds.heightM * 0.8,
                  activeBounds.lengthM / 2,
                ]}
                intensity={20}
                distance={Math.max(activeBounds.widthM, activeBounds.lengthM) * 3}
                decay={1.5}
              />
              {/* Draft edits rescale the already-loaded GLB for visual preview only. */}
              <group scale={meshScale}>
                <primitive object={gltfScene} />
              </group>
              {showLabels && <DimensionLabels bounds={activeBounds} />}
              <CameraRig bounds={activeBounds} preset={preset} />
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
