import * as THREE from 'three';
import type { SceneBounds } from './scene';

export interface ProcessedSceneOptions {
  /**
   * Optional point size applied to prepared THREE.PointsMaterial clones.
   * Non-finite or non-positive values are ignored.
   */
  pointSize?: number;
}

export interface ProcessedScene {
  object: THREE.Group;
  bounds: SceneBounds;
  /** World-space bounds of all meshes and point clouds in the processed scene. */
  box: THREE.Box3;
  center: THREE.Vector3;
  size: THREE.Vector3;
  /** Radius of a bounding sphere around the whole processed scene. */
  radius: number;
  texturedSurfaceCount: number;
  fallbackSurfaceCount: number;
  surfaceNames: string[];
  pointCloudCount: number;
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

function unionGeometryBounds(
  box: THREE.Box3,
  object: THREE.Object3D,
  geometry: THREE.BufferGeometry,
): void {
  if (!geometry.boundingBox) geometry.computeBoundingBox();
  if (geometry.boundingBox) {
    box.union(geometry.boundingBox.clone().applyMatrix4(object.matrixWorld));
  }
}

/**
 * Clone and prepare the loaded GLB:
 * - Meshes get double-sided materials so interior surfaces are visible from
 *   inside, plus neutral fallbacks when no texture map is present.
 * - Points keep their vertex colors (when present), render with
 *   `sizeAttenuation = false`, and only receive a fallback color when neither
 *   geometry vertex colors nor an explicit material color is available.
 * - Anything else is safely skipped.
 *
 * Never constructs fake geometry.
 */
export function processGltfScene(
  source: THREE.Group,
  options: ProcessedSceneOptions = {},
): ProcessedScene {
  const clone = source.clone(true);
  clone.updateMatrixWorld(true);

  const pointSize = options.pointSize;
  const requestedPointSize =
    typeof pointSize === 'number' && Number.isFinite(pointSize) && pointSize > 0
      ? pointSize
      : null;

  let texturedSurfaceCount = 0;
  let fallbackSurfaceCount = 0;
  let pointCloudCount = 0;
  const surfaceNames: string[] = [];

  clone.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (mesh.isMesh) {
      if (!mesh.material) return;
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
      return;
    }

    const points = child as THREE.Points;
    if (points.isPoints) {
      if (!points.material) return;
      pointCloudCount += 1;

      const geometry = points.geometry as THREE.BufferGeometry | undefined;
      const hasVertexColors = Boolean(geometry?.getAttribute('color'));

      const preparePointsMaterial = (material: THREE.Material): THREE.Material => {
        const next = material.clone();
        const pointsMaterial = next as THREE.PointsMaterial;
        if (pointsMaterial.isPointsMaterial) {
          pointsMaterial.sizeAttenuation = false;
          pointsMaterial.vertexColors = hasVertexColors;
          if (
            !hasVertexColors &&
            (!pointsMaterial.color || isWhite(pointsMaterial.color))
          ) {
            pointsMaterial.color = new THREE.Color(
              fallbackColor(`${points.name} ${pointsMaterial.name}`),
            );
          }
          if (requestedPointSize !== null) {
            pointsMaterial.size = requestedPointSize;
          }
          pointsMaterial.needsUpdate = true;
        }
        return next;
      };

      points.material = Array.isArray(points.material)
        ? points.material.map(preparePointsMaterial)
        : preparePointsMaterial(points.material);
    }
  });

  // Compute bounds ignoring visibility (so hiding the ceiling does not change
  // the room dimensions). Includes meshes and point clouds.
  const box = new THREE.Box3();
  clone.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (mesh.isMesh && mesh.geometry) {
      unionGeometryBounds(box, mesh, mesh.geometry);
      return;
    }
    const points = child as THREE.Points;
    if (points.isPoints && points.geometry) {
      unionGeometryBounds(box, points, points.geometry);
    }
  });
  const size = box.isEmpty() ? new THREE.Vector3() : box.getSize(new THREE.Vector3());
  if (!(size.x > 0 && size.y > 0 && size.z > 0)) {
    throw new Error('Loaded GLB has no measurable 3D extent');
  }
  const center = box.getCenter(new THREE.Vector3());
  const sphere = box.getBoundingSphere(new THREE.Sphere());

  return {
    object: clone,
    bounds: { widthM: size.x, heightM: size.y, lengthM: size.z },
    box,
    center,
    size,
    radius: sphere.radius,
    texturedSurfaceCount,
    fallbackSurfaceCount,
    surfaceNames,
    pointCloudCount,
  };
}
