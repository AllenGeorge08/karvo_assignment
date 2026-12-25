// @vitest-environment node
import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { processGltfScene } from '../lib/gltfScene';

describe('processGltfScene', () => {
  it('preserves mesh processing: double-sided materials, fallbacks and counts', () => {
    const group = new THREE.Group();

    const floorMaterial = new THREE.MeshStandardMaterial({ color: 0xffffff });
    const floor = new THREE.Mesh(new THREE.BoxGeometry(4, 0.1, 3), floorMaterial);
    floor.name = 'floor';
    group.add(floor);

    const wallMaterial = new THREE.MeshStandardMaterial({
      color: new THREE.Color('rgb(120, 90, 80)'),
      map: new THREE.Texture(),
    });
    const wall = new THREE.Mesh(new THREE.BoxGeometry(4, 2.7, 0.1), wallMaterial);
    wall.name = 'wall_x_min';
    group.add(wall);

    const processed = processGltfScene(group);

    expect(processed.texturedSurfaceCount).toBe(1);
    expect(processed.fallbackSurfaceCount).toBe(1);
    expect(processed.surfaceNames).toEqual(['floor', 'wall_x_min']);
    expect(processed.pointCloudCount).toBe(0);
    expect(processed.bounds.widthM).toBeCloseTo(4, 5);
    expect(processed.bounds.heightM).toBeCloseTo(2.7, 5);
    expect(processed.bounds.lengthM).toBeCloseTo(3, 5);
    expect(processed.radius).toBeGreaterThan(0);

    const processedFloor = processed.object.getObjectByName('floor') as THREE.Mesh;
    const processedWall = processed.object.getObjectByName('wall_x_min') as THREE.Mesh;
    const floorResult = processedFloor.material as THREE.MeshStandardMaterial;
    const wallResult = processedWall.material as THREE.MeshStandardMaterial;

    expect(floorResult).not.toBe(floorMaterial);
    expect(floorResult.side).toBe(THREE.DoubleSide);
    expect(floorResult.roughness).toBe(1);
    expect(floorResult.metalness).toBe(0);
    expect(floorResult.color.getHexString()).toBe('8b8f96');
    expect(wallResult.side).toBe(THREE.DoubleSide);
    expect(wallResult.color.getHexString()).toBe('785a50');
  });

  it('prepares points with vertex colors, transformed bounds and point size', () => {
    const group = new THREE.Group();
    group.position.set(10, 5, -5);

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      'position',
      new THREE.Float32BufferAttribute([-2, -1, 3, 4, 2, 7, 0, 1, 5], 3),
    );
    geometry.setAttribute(
      'color',
      new THREE.Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1], 3),
    );

    const sourceMaterial = new THREE.PointsMaterial({
      size: 4,
      sizeAttenuation: true,
      vertexColors: false,
      color: 0xffffff,
    });
    const points = new THREE.Points(geometry, sourceMaterial);
    points.name = 'scan';
    group.add(points);

    const processed = processGltfScene(group, { pointSize: 2.5 });

    expect(processed.pointCloudCount).toBe(1);
    expect(processed.surfaceNames).toEqual([]);
    expect(processed.texturedSurfaceCount).toBe(0);
    expect(processed.fallbackSurfaceCount).toBe(0);
    expect(processed.bounds.widthM).toBeCloseTo(6, 5);
    expect(processed.bounds.heightM).toBeCloseTo(3, 5);
    expect(processed.bounds.lengthM).toBeCloseTo(4, 5);
    expect(processed.box.min.toArray()).toEqual([8, 4, -2]);
    expect(processed.box.max.toArray()).toEqual([14, 7, 2]);
    expect(processed.center.toArray()).toEqual([11, 5.5, 0]);
    expect(processed.radius).toBeGreaterThan(0);

    const processedPoints = processed.object.getObjectByName('scan') as THREE.Points;
    const material = processedPoints.material as THREE.PointsMaterial;
    expect(material).not.toBe(sourceMaterial);
    expect(material.isPointsMaterial).toBe(true);
    expect(material.sizeAttenuation).toBe(false);
    expect(material.vertexColors).toBe(true);
    expect(material.size).toBe(2.5);
    // Vertex colors are preserved; no fallback tint is applied.
    expect(material.color.getHexString()).toBe('ffffff');
  });

  it('applies a fallback color and keeps source size when no vertex colors or point size', () => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      'position',
      new THREE.Float32BufferAttribute([0, 0, 0, 2, 1, 0, 1, 2, 3], 3),
    );
    const sourceMaterial = new THREE.PointsMaterial({
      size: 3,
      sizeAttenuation: true,
      color: 0xffffff,
    });
    const points = new THREE.Points(geometry, sourceMaterial);
    points.name = 'scan';
    const group = new THREE.Group();
    group.add(points);

    const processed = processGltfScene(group);
    const processedPoints = processed.object.getObjectByName('scan') as THREE.Points;
    const material = processedPoints.material as THREE.PointsMaterial;

    expect(material.sizeAttenuation).toBe(false);
    expect(material.vertexColors).toBe(false);
    expect(material.size).toBe(3);
    expect(material.color.getHexString()).toBe('b0b4b8');
    expect(processed.pointCloudCount).toBe(1);
    expect(processed.texturedSurfaceCount).toBe(0);
    expect(processed.fallbackSurfaceCount).toBe(0);
  });
});
