// @vitest-environment node
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { describe, expect, it } from 'vitest';
import type { RoomScene } from '../api/types';

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const demoRoot = path.join(frontendRoot, 'public/demo');

describe('actual synced GLB parsed by Three.js GLTFLoader', () => {
  it('parses into the six room surfaces with bounds matching generated metadata', async () => {
    const glb = readFileSync(path.join(demoRoot, 'room.glb'));
    const arrayBuffer = glb.buffer.slice(
      glb.byteOffset,
      glb.byteOffset + glb.byteLength,
    ) as ArrayBuffer;
    const sceneFile = JSON.parse(
      readFileSync(path.join(demoRoot, 'room_scene.json'), 'utf8'),
    ) as RoomScene;

    const gltf = await new Promise<{ scene: THREE.Group }>((resolve, reject) => {
      new GLTFLoader().parse(arrayBuffer, '', resolve, reject);
    });

    gltf.scene.updateMatrixWorld(true);
    const names: string[] = [];
    gltf.scene.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) names.push(child.name);
    });
    expect(names.sort()).toEqual(
      ['ceiling', 'floor', 'wall_x_max', 'wall_x_min', 'wall_z_max', 'wall_z_min'].sort(),
    );

    const box = new THREE.Box3().setFromObject(gltf.scene);
    const size = box.getSize(new THREE.Vector3());
    // Coordinates: X = width, Y = height, Z = length.
    expect(size.x).toBeCloseTo(sceneFile.dimensions.width.value_m, 3);
    expect(size.y).toBeCloseTo(sceneFile.dimensions.height.value_m, 3);
    expect(size.z).toBeCloseTo(sceneFile.dimensions.length.value_m, 3);
  });
});
