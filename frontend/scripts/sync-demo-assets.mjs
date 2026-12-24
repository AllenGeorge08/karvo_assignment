#!/usr/bin/env node
/**
 * Sync the generated demo-room artifacts from the backend storage directory
 * into frontend/public/demo so the isolated DemoAdapter can fetch them as
 * static assets.
 *
 * Source of truth: ../storage/rooms/demo-room/
 * Destination:     ./public/demo/
 *
 * No values are hardcoded: everything copied here is the actual output of the
 * backend pipeline. Re-run with `npm run sync-demo` after regenerating outputs.
 */
import { cp, mkdir, rm, stat } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(here, '..');
const sourceRoot = path.resolve(frontendRoot, '../storage/rooms/demo-room');
const destRoot = path.resolve(frontendRoot, 'public/demo');

const REQUIRED_FILES = [
  'room_scene.json',
  'scene/room.glb',
  'video_processing_result.json',
  'visual_assets.json',
];

// Optional artifacts: copied when present, omitted otherwise.
const OPTIONAL_FILES = [
  'room_estimation.json',
  'sparse_reconstruction.json',
];

// Directories copied recursively when present.
const DIRECTORIES = ['frames', 'vision'];

function fail(message) {
  console.error(`[sync-demo] ${message}`);
  process.exit(1);
}

async function main() {
  if (!existsSync(sourceRoot)) {
    fail(`demo source directory not found: ${sourceRoot}`);
  }
  for (const rel of REQUIRED_FILES) {
    const file = path.join(sourceRoot, rel);
    if (!existsSync(file)) {
      fail(`required demo artifact missing: ${file}`);
    }
  }

  await rm(destRoot, { recursive: true, force: true });
  await mkdir(destRoot, { recursive: true });

  const copied = [];
  for (const rel of REQUIRED_FILES) {
    const dest = path.join(destRoot, rel);
    await mkdir(path.dirname(dest), { recursive: true });
    await cp(path.join(sourceRoot, rel), dest);
    copied.push(rel);
  }

  for (const rel of OPTIONAL_FILES) {
    const src = path.join(sourceRoot, rel);
    if (existsSync(src)) {
      await cp(src, path.join(destRoot, rel));
      copied.push(rel);
    }
  }

  for (const dir of DIRECTORIES) {
    const src = path.join(sourceRoot, dir);
    if (existsSync(src)) {
      await cp(src, path.join(destRoot, dir), { recursive: true });
      copied.push(`${dir}/`);
    }
  }

  // The viewer/export URL is /demo/room.glb. Also keep the original nested
  // path (scene/room.glb) so the synced layout mirrors the storage layout.
  await cp(path.join(sourceRoot, 'scene/room.glb'), path.join(destRoot, 'room.glb'));
  copied.push('room.glb (copy of scene/room.glb)');

  const glbStat = await stat(path.join(destRoot, 'room.glb'));
  console.log(`[sync-demo] synced ${copied.length} entries from ${sourceRoot}`);
  for (const rel of copied) console.log(`  - ${rel}`);
  console.log(`[sync-demo] /demo/room.glb is ${glbStat.size} bytes`);
}

main().catch((error) => fail(error instanceof Error ? error.stack ?? error.message : String(error)));
