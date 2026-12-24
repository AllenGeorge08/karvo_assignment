"""Rectangular room mesh generation, texture application and GLB export.

Public entry point: :func:`generate_scene`.

Coordinate convention (frozen):
    X = width, Y = height, Z = length, origin = floor-level room corner.
All units are meters. Surfaces face into the room so an interior viewer sees
them without relying on double-sided rendering (materials are still exported
double-sided for robustness).
"""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from app.schemas import (
    AssetRef,
    CalibrationRequest,
    ErrorCode,
    RoomScene,
    VisualAssets,
    WallId,
    WallImageCandidate,
    WarningMessage,
)

from .calibration import validate_calibration
from .geometry_estimator import GeometryError, compute_room_bounds

__all__ = [
    "GeometryError",
    "build_surface_meshes",
    "generate_room_scene",
    "generate_scene",
    "reload_and_validate_glb",
    "validate_surface_orientation",
]

_STAGE = "scene"

_SURFACE_ORDER: tuple[WallId, ...] = (
    WallId.FLOOR,
    WallId.CEILING,
    WallId.WALL_X_MIN,
    WallId.WALL_X_MAX,
    WallId.WALL_Z_MIN,
    WallId.WALL_Z_MAX,
)

# Neutral fallback colours (RGBA uint8) used when no validated texture exists.
_FALLBACK_COLORS: dict[WallId, tuple[int, int, int, int]] = {
    WallId.FLOOR: (170, 170, 170, 255),
    WallId.CEILING: (225, 225, 225, 255),
    WallId.WALL_X_MIN: (200, 200, 195, 255),
    WallId.WALL_X_MAX: (200, 200, 195, 255),
    WallId.WALL_Z_MIN: (195, 195, 200, 255),
    WallId.WALL_Z_MAX: (195, 195, 200, 255),
}

# Expected inward unit normals for the frozen coordinate convention.
_EXPECTED_INWARD_NORMALS: dict[WallId, tuple[float, float, float]] = {
    WallId.FLOOR: (0.0, 1.0, 0.0),
    WallId.CEILING: (0.0, -1.0, 0.0),
    WallId.WALL_X_MIN: (1.0, 0.0, 0.0),
    WallId.WALL_X_MAX: (-1.0, 0.0, 0.0),
    WallId.WALL_Z_MIN: (0.0, 0.0, 1.0),
    WallId.WALL_Z_MAX: (0.0, 0.0, -1.0),
}

# Axis index (X=0, Y=1, Z=2) along which each surface plane is constant.
_SURFACE_PLANE_AXIS: dict[WallId, int] = {
    WallId.FLOOR: 1,
    WallId.CEILING: 1,
    WallId.WALL_X_MIN: 0,
    WallId.WALL_X_MAX: 0,
    WallId.WALL_Z_MIN: 2,
    WallId.WALL_Z_MAX: 2,
}


@dataclass(frozen=True)
class _SurfaceGeometry:
    vertices: tuple[tuple[float, float, float], ...]
    faces: tuple[tuple[int, int, int], ...]
    uv: tuple[tuple[float, float], ...]


def _surface_geometry(width: float, length: float, height: float) -> dict[WallId, _SurfaceGeometry]:
    """Build exact vertex/face/uv data for the six room surfaces."""

    # Winding is chosen so each face normal points into the room.
    return {
        WallId.FLOOR: _SurfaceGeometry(
            vertices=(
                (0.0, 0.0, 0.0),
                (width, 0.0, 0.0),
                (width, 0.0, length),
                (0.0, 0.0, length),
            ),
            faces=((0, 2, 1), (0, 3, 2)),
            uv=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        ),
        WallId.CEILING: _SurfaceGeometry(
            vertices=(
                (0.0, height, 0.0),
                (width, height, 0.0),
                (width, height, length),
                (0.0, height, length),
            ),
            faces=((0, 1, 2), (0, 2, 3)),
            uv=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        ),
        WallId.WALL_X_MIN: _SurfaceGeometry(
            vertices=(
                (0.0, 0.0, 0.0),
                (0.0, height, 0.0),
                (0.0, height, length),
                (0.0, 0.0, length),
            ),
            faces=((0, 1, 2), (0, 2, 3)),
            uv=((0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)),
        ),
        WallId.WALL_X_MAX: _SurfaceGeometry(
            vertices=(
                (width, 0.0, 0.0),
                (width, height, 0.0),
                (width, height, length),
                (width, 0.0, length),
            ),
            faces=((0, 2, 1), (0, 3, 2)),
            uv=((1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)),
        ),
        WallId.WALL_Z_MIN: _SurfaceGeometry(
            vertices=(
                (0.0, 0.0, 0.0),
                (width, 0.0, 0.0),
                (width, height, 0.0),
                (0.0, height, 0.0),
            ),
            faces=((0, 1, 2), (0, 2, 3)),
            uv=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        ),
        WallId.WALL_Z_MAX: _SurfaceGeometry(
            vertices=(
                (0.0, 0.0, length),
                (width, 0.0, length),
                (width, height, length),
                (0.0, height, length),
            ),
            faces=((0, 2, 1), (0, 3, 2)),
            uv=((1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0)),
        ),
    }


def _fallback_material(wall_id: WallId) -> PBRMaterial:
    return PBRMaterial(
        name=f"{wall_id.value}_fallback",
        baseColorFactor=list(_FALLBACK_COLORS[wall_id]),
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )


def _textured_material(wall_id: WallId, image: Image.Image) -> PBRMaterial:
    return PBRMaterial(
        name=f"{wall_id.value}_texture",
        baseColorTexture=image,
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )


def build_surface_meshes(
    width_m: float,
    length_m: float,
    height_m: float,
    *,
    textures: dict[WallId, Image.Image] | None = None,
) -> dict[WallId, trimesh.Trimesh]:
    """Build the six surface meshes in meters with exact shared coordinates.

    Exposed for tests and higher-level tooling. ``textures`` maps a surface to
    an already-loaded PIL image; surfaces without one receive a neutral
    fallback material.
    """

    geometry = _surface_geometry(float(width_m), float(length_m), float(height_m))
    textures = textures or {}
    meshes: dict[WallId, trimesh.Trimesh] = {}
    for wall_id in _SURFACE_ORDER:
        spec = geometry[wall_id]
        mesh = trimesh.Trimesh(
            vertices=np.asarray(spec.vertices, dtype=np.float64),
            faces=np.asarray(spec.faces, dtype=np.int64),
            process=False,
        )
        image = textures.get(wall_id)
        material = (
            _textured_material(wall_id, image)
            if image is not None
            else _fallback_material(wall_id)
        )
        mesh.visual = TextureVisuals(
            uv=np.asarray(spec.uv, dtype=np.float64),
            material=material,
        )
        meshes[wall_id] = mesh
    return meshes


def _surface_plane_coordinate(
    wall_id: WallId,
    *,
    width_m: float,
    length_m: float,
    height_m: float,
) -> float:
    if wall_id is WallId.FLOOR:
        return 0.0
    if wall_id is WallId.CEILING:
        return height_m
    if wall_id is WallId.WALL_X_MIN:
        return 0.0
    if wall_id is WallId.WALL_X_MAX:
        return width_m
    if wall_id is WallId.WALL_Z_MIN:
        return 0.0
    return length_m


def _expected_surface_bounds(
    wall_id: WallId,
    *,
    width_m: float,
    length_m: float,
    height_m: float,
) -> np.ndarray:
    bounds = np.array(
        [[0.0, 0.0, 0.0], [width_m, height_m, length_m]], dtype=np.float64
    )
    axis = _SURFACE_PLANE_AXIS[wall_id]
    plane = _surface_plane_coordinate(
        wall_id, width_m=width_m, length_m=length_m, height_m=height_m
    )
    bounds[0, axis] = plane
    bounds[1, axis] = plane
    return bounds


def validate_surface_orientation(
    meshes: Mapping[WallId, trimesh.Trimesh],
    *,
    width_m: float,
    length_m: float,
    height_m: float,
    tolerance: float = 1e-6,
    error_code: ErrorCode = ErrorCode.SCENE_GENERATION_FAILED,
) -> None:
    """Verify surface planes, bounds, winding consistency and inward normals.

    Raises :class:`GeometryError` with ``error_code`` if any of the six
    rectangular surfaces is missing, off its plane, outside the room bounds,
    inconsistently wound, or has a face normal opposite the expected inward
    direction.
    """

    missing = [wall_id.value for wall_id in _SURFACE_ORDER if wall_id not in meshes]
    if missing:
        raise GeometryError(
            error_code,
            "Room mesh is missing required surfaces",
            {"missing_surfaces": missing},
        )
    room_min = np.zeros(3, dtype=np.float64)
    room_max = np.array([width_m, height_m, length_m], dtype=np.float64)

    for wall_id in _SURFACE_ORDER:
        mesh = meshes[wall_id]

        def fail(reason: str, extra: dict[str, Any] | None = None) -> NoReturn:
            raise GeometryError(
                error_code,
                f"Invalid orientation for {wall_id.value}: {reason}",
                {"wall_id": wall_id.value, "reason": reason, **(extra or {})},
            )

        if not isinstance(mesh, trimesh.Trimesh):
            fail("surface is not a Trimesh")
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or len(vertices) == 0
            or not np.all(np.isfinite(vertices))
        ):
            fail("surface vertices are empty or non-finite")
        if len(mesh.faces) == 0:
            fail("surface has no faces")
        if np.any(vertices < room_min - tolerance) or np.any(
            vertices > room_max + tolerance
        ):
            fail("vertices lie outside room bounds", {"bounds": mesh.bounds.tolist()})

        axis = _SURFACE_PLANE_AXIS[wall_id]
        plane = _surface_plane_coordinate(
            wall_id, width_m=width_m, length_m=length_m, height_m=height_m
        )
        if not np.allclose(vertices[:, axis], plane, atol=tolerance, rtol=0.0):
            fail(
                f"vertices do not lie on plane coordinate {axis}={plane}",
                {"plane_axis": axis, "expected_plane_m": plane},
            )

        expected_bounds = _expected_surface_bounds(
            wall_id, width_m=width_m, length_m=length_m, height_m=height_m
        )
        actual_bounds = np.asarray(mesh.bounds, dtype=np.float64)
        if not np.allclose(actual_bounds, expected_bounds, atol=tolerance, rtol=0.0):
            fail(
                "surface bounds do not match expected rectangular surface",
                {
                    "expected_bounds_m": expected_bounds.tolist(),
                    "actual_bounds_m": actual_bounds.tolist(),
                },
            )

        if not mesh.is_winding_consistent:
            fail("surface face winding is inconsistent")
        normals = np.asarray(mesh.face_normals, dtype=np.float64)
        expected_normal = np.asarray(
            _EXPECTED_INWARD_NORMALS[wall_id], dtype=np.float64
        )
        if normals.shape != (len(mesh.faces), 3) or not np.all(np.isfinite(normals)):
            fail("surface face normals are invalid")
        if not np.allclose(normals, expected_normal, atol=tolerance, rtol=0.0):
            fail(
                "face normals do not match expected inward direction",
                {
                    "expected_normal": expected_normal.tolist(),
                    "actual_normals": normals.tolist(),
                },
            )


def _validate_room_id(room_id: Any) -> str:
    if not isinstance(room_id, str) or not room_id.strip():
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            "room_id must be a non-empty string",
        )
    if (
        "/" in room_id
        or "\\" in room_id
        or "\x00" in room_id
        or room_id in {".", ".."}
        or ".." in room_id
    ):
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            "room_id must not contain path separators or traversal segments",
            {"room_id": room_id},
        )
    return room_id


def _resolve_asset_path(room_storage_dir: Path, relative_path: str) -> Path | None:
    if not isinstance(relative_path, str) or not relative_path:
        return None
    if "\x00" in relative_path:
        return None
    rel = Path(relative_path)
    if rel.is_absolute():
        return None
    try:
        root = room_storage_dir.resolve()
        candidate = (room_storage_dir / rel).resolve()
        candidate.relative_to(root)
    except (OSError, ValueError):
        return None
    return candidate


def _asset_ref(room_id: str, relative_path: str) -> AssetRef:
    return AssetRef(
        relative_path=relative_path,
        url=f"/api/rooms/{room_id}/assets/{relative_path}",
    )


def _load_texture_source(
    room_storage_dir: Path,
    candidate: WallImageCandidate,
    *,
    room_id: str,
    staging_textures_dir: Path,
) -> tuple[Image.Image, AssetRef]:
    """Validate, copy and load one labeled wall texture into staging.

    Raises ``_TextureFallback`` on any unreadable/missing/unsafe asset so the
    caller can fall back to a neutral material without failing the scene.
    """

    source_path = _resolve_asset_path(
        room_storage_dir, candidate.image.relative_path
    )
    if source_path is None or not source_path.is_file():
        raise _TextureFallback(
            f"{candidate.wall.value} texture asset is missing or outside room storage"
        )
    try:
        with Image.open(source_path) as opened:
            opened.load()
            image = opened.convert("RGB")
    except Exception as exc:  # PIL raises several exception types
        raise _TextureFallback(
            f"{candidate.wall.value} texture asset is unreadable: {exc}"
        ) from exc

    suffix = source_path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png"}:
        filename = f"{candidate.wall.value}{suffix}"
    else:
        filename = f"{candidate.wall.value}.png"
    destination = staging_textures_dir / filename
    try:
        staging_textures_dir.mkdir(parents=True, exist_ok=True)
        if suffix in {".jpg", ".jpeg", ".png"}:
            shutil.copyfile(source_path, destination)
        else:
            image.save(destination, format="PNG")
    except OSError as exc:
        raise _TextureFallback(
            f"could not copy {candidate.wall.value} texture into scene: {exc}"
        ) from exc

    relative_path = f"scene/textures/{filename}"
    return image, _asset_ref(room_id, relative_path)


class _TextureFallback(Exception):
    """Internal signal that one texture could not be applied."""


def _prepare_textures(
    *,
    room_id: str,
    room_storage_dir: Path,
    visual_assets: VisualAssets | None,
    staging_textures_dir: Path,
) -> tuple[dict[WallId, Image.Image], dict[WallId, AssetRef], list[WarningMessage]]:
    warnings: list[WarningMessage] = []
    images: dict[WallId, Image.Image] = {}
    refs: dict[WallId, AssetRef] = {}
    fallback_walls: list[WallId] = list(_SURFACE_ORDER)

    if visual_assets is None:
        warnings.append(
            WarningMessage(
                code="TEXTURE_FALLBACK_USED",
                message="No visual assets supplied; using neutral materials for all surfaces.",
                stage=_STAGE,
            )
        )
        return images, refs, warnings

    if not isinstance(visual_assets, VisualAssets):
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            "visual_assets must be a VisualAssets instance or None",
            {"type": type(visual_assets).__name__},
        )
    if visual_assets.room_id != room_id:
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            "visual_assets.room_id does not match the scene room_id",
            {"room_id": room_id, "visual_assets_room_id": visual_assets.room_id},
        )

    if not visual_assets.available:
        warnings.append(
            WarningMessage(
                code="TEXTURE_FALLBACK_USED",
                message="Visual assets are unavailable; using neutral materials for all surfaces.",
                stage=_STAGE,
            )
        )
        return images, refs, warnings

    unlabeled_count = 0
    duplicate_walls: set[WallId] = set()
    selected: dict[WallId, WallImageCandidate] = {}
    for candidate in visual_assets.wall_candidates:
        if candidate.wall is None:
            unlabeled_count += 1
            continue
        if candidate.wall in selected:
            duplicate_walls.add(candidate.wall)
            continue
        selected[candidate.wall] = candidate

    if unlabeled_count:
        warnings.append(
            WarningMessage(
                code="UNLABELED_WALL_CANDIDATES_IGNORED",
                message=(
                    f"Ignored {unlabeled_count} wall candidate(s) without an explicit "
                    "wall orientation; orientations are not fabricated."
                ),
                stage=_STAGE,
            )
        )
    if duplicate_walls:
        warnings.append(
            WarningMessage(
                code="DUPLICATE_WALL_CANDIDATES_IGNORED",
                message=(
                    "Ignored duplicate wall candidates for: "
                    + ", ".join(sorted(w.value for w in duplicate_walls))
                    + " (first candidate kept)."
                ),
                stage=_STAGE,
            )
        )

    for wall_id in _SURFACE_ORDER:
        candidate = selected.get(wall_id)
        if candidate is None:
            continue
        try:
            image, ref = _load_texture_source(
                room_storage_dir,
                candidate,
                room_id=room_id,
                staging_textures_dir=staging_textures_dir,
            )
        except _TextureFallback as exc:
            warnings.append(
                WarningMessage(
                    code="TEXTURE_FALLBACK_USED",
                    message=f"{exc}; using neutral material for {wall_id.value}.",
                    stage=_STAGE,
                )
            )
            continue
        images[wall_id] = image
        refs[wall_id] = ref
        fallback_walls.remove(wall_id)

    if fallback_walls:
        warnings.append(
            WarningMessage(
                code="TEXTURE_FALLBACK_USED",
                message=(
                    "Neutral materials used for surfaces without explicit textures: "
                    + ", ".join(w.value for w in fallback_walls)
                ),
                stage=_STAGE,
            )
        )
    return images, refs, warnings


def _export_scene_glb(
    scene: trimesh.Scene,
    glb_path: Path,
) -> None:
    try:
        data = scene.export(file_type="glb")
    except Exception as exc:
        raise GeometryError(
            ErrorCode.GLB_EXPORT_FAILED,
            f"Trimesh GLB export failed: {exc}",
            {"error_type": type(exc).__name__},
        ) from exc
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise GeometryError(
            ErrorCode.GLB_EXPORT_FAILED,
            "Trimesh GLB export produced empty output",
        )
    try:
        glb_path.parent.mkdir(parents=True, exist_ok=True)
        glb_path.write_bytes(bytes(data))
    except OSError as exc:
        raise GeometryError(
            ErrorCode.GLB_EXPORT_FAILED,
            f"Could not write GLB file: {exc}",
            {"error_type": type(exc).__name__},
        ) from exc


def reload_and_validate_glb(
    glb_path: str | Path,
    *,
    width_m: float,
    length_m: float,
    height_m: float,
    tolerance: float = 1e-4,
) -> trimesh.Scene:
    """Reload an exported GLB with Trimesh and verify bounds and surface area."""

    path = Path(glb_path)
    if not path.is_file():
        raise GeometryError(
            ErrorCode.GLB_EXPORT_FAILED,
            "Exported GLB file does not exist",
            {"path": str(path)},
        )
    try:
        loaded = trimesh.load(path, file_type="glb", force="scene")
    except Exception as exc:
        raise GeometryError(
            ErrorCode.GLB_EXPORT_FAILED,
            f"Exported GLB could not be reloaded: {exc}",
            {"error_type": type(exc).__name__},
        ) from exc

    if not isinstance(loaded, trimesh.Scene) or len(loaded.geometry) == 0:
        raise GeometryError(
            ErrorCode.GLB_EXPORT_FAILED,
            "Reloaded GLB contains no geometry",
        )
    bounds = np.asarray(loaded.bounds, dtype=np.float64)
    expected = np.asarray(
        [[0.0, 0.0, 0.0], [width_m, height_m, length_m]], dtype=np.float64
    )
    if bounds.shape != (2, 3) or not np.all(np.isfinite(bounds)):
        raise GeometryError(
            ErrorCode.GLB_EXPORT_FAILED,
            "Reloaded GLB has invalid bounds",
        )
    if not np.allclose(bounds, expected, atol=tolerance, rtol=0.0):
        raise GeometryError(
            ErrorCode.GLB_EXPORT_FAILED,
            "Reloaded GLB bounds do not match requested room dimensions",
            {
                "expected_bounds": expected.tolist(),
                "actual_bounds": bounds.tolist(),
            },
        )
    expected_area = 2.0 * (
        width_m * length_m + width_m * height_m + length_m * height_m
    )
    actual_area = float(loaded.area)
    if not np.isfinite(actual_area) or abs(actual_area - expected_area) > max(
        tolerance, expected_area * tolerance
    ):
        raise GeometryError(
            ErrorCode.GLB_EXPORT_FAILED,
            "Reloaded GLB surface area does not match a rectangular room",
            {
                "expected_area_m2": expected_area,
                "actual_area_m2": actual_area,
            },
        )

    reloaded_meshes: dict[WallId, trimesh.Trimesh] = {}
    for name, geometry in loaded.geometry.items():
        try:
            wall_id = WallId(name)
        except ValueError:
            continue
        if isinstance(geometry, trimesh.Trimesh):
            reloaded_meshes[wall_id] = geometry
    validate_surface_orientation(
        reloaded_meshes,
        width_m=width_m,
        length_m=length_m,
        height_m=height_m,
        tolerance=tolerance,
        error_code=ErrorCode.GLB_EXPORT_FAILED,
    )
    return loaded


def _swap_scene_into_place(staging_dir: Path, scene_dir: Path) -> None:
    """Atomically-enough replace the scene directory, preserving old data on failure."""

    backup_dir = scene_dir.parent / f".scene-backup-{uuid.uuid4().hex}"
    moved_old = False
    try:
        if scene_dir.exists():
            scene_dir.rename(backup_dir)
            moved_old = True
        staging_dir.rename(scene_dir)
    except OSError as exc:
        if moved_old and backup_dir.exists() and not scene_dir.exists():
            try:
                backup_dir.rename(scene_dir)
            except OSError:
                pass
        raise GeometryError(
            ErrorCode.SCENE_GENERATION_FAILED,
            f"Could not publish generated scene: {exc}",
            {"error_type": type(exc).__name__},
        ) from exc
    if moved_old:
        shutil.rmtree(backup_dir, ignore_errors=True)


def generate_scene(
    room_id: str,
    calibration: CalibrationRequest,
    room_storage_dir: str | Path,
    visual_assets: VisualAssets | None = None,
    *,
    generated_at: datetime | None = None,
) -> RoomScene:
    """Generate and publish ``scene/room.glb`` and return the shared ``RoomScene``.

    The scene is built in a sibling staging directory, reload-validated with
    Trimesh, then swapped into ``scene/``. A failed rerun leaves a previously
    published valid scene untouched.
    """

    room_id = _validate_room_id(room_id)
    validated = validate_calibration(calibration)
    width_m, length_m, height_m = (
        validated.width_m,
        validated.length_m,
        validated.height_m,
    )
    bounds = compute_room_bounds(width_m, length_m, height_m)

    if generated_at is None:
        generated_at = datetime.now(timezone.utc)
    elif generated_at.tzinfo is None:
        raise GeometryError(
            ErrorCode.VALIDATION_ERROR,
            "generated_at must be timezone-aware UTC",
        )
    else:
        generated_at = generated_at.astimezone(timezone.utc)

    room_dir = Path(room_storage_dir)
    if not room_id:
        raise GeometryError(ErrorCode.VALIDATION_ERROR, "room_id is required")
    try:
        room_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise GeometryError(
            ErrorCode.SCENE_GENERATION_FAILED,
            f"Could not prepare room storage directory: {exc}",
            {"error_type": type(exc).__name__},
        ) from exc
    if not room_dir.is_dir():
        raise GeometryError(
            ErrorCode.SCENE_GENERATION_FAILED,
            "room_storage_dir is not a directory",
        )

    staging_dir = room_dir / f".scene-staging-{uuid.uuid4().hex}"
    scene_dir = room_dir / "scene"
    try:
        staging_dir.mkdir(parents=True, exist_ok=False)
        staging_textures_dir = staging_dir / "textures"

        images, wall_textures, warnings = _prepare_textures(
            room_id=room_id,
            room_storage_dir=room_dir,
            visual_assets=visual_assets,
            staging_textures_dir=staging_textures_dir,
        )

        try:
            meshes = build_surface_meshes(
                width_m, length_m, height_m, textures=images
            )
            validate_surface_orientation(
                meshes,
                width_m=width_m,
                length_m=length_m,
                height_m=height_m,
            )
            trimesh_scene = trimesh.Scene()
            for wall_id in _SURFACE_ORDER:
                trimesh_scene.add_geometry(
                    meshes[wall_id],
                    node_name=wall_id.value,
                    geom_name=wall_id.value,
                )
        except GeometryError:
            raise
        except Exception as exc:
            raise GeometryError(
                ErrorCode.SCENE_GENERATION_FAILED,
                f"Could not build room mesh: {exc}",
                {"error_type": type(exc).__name__},
            ) from exc

        staging_glb = staging_dir / "room.glb"
        _export_scene_glb(trimesh_scene, staging_glb)
        reload_and_validate_glb(
            staging_glb,
            width_m=width_m,
            length_m=length_m,
            height_m=height_m,
        )
        glb_size_bytes = staging_glb.stat().st_size
        if glb_size_bytes < 1:
            raise GeometryError(
                ErrorCode.GLB_EXPORT_FAILED,
                "Exported GLB file is empty",
            )

        # Verify every applied texture exists in staging before publishing.
        for ref in wall_textures.values():
            if not (staging_dir / ref.relative_path.removeprefix("scene/")).is_file():
                raise GeometryError(
                    ErrorCode.SCENE_GENERATION_FAILED,
                    "Applied wall texture is missing from staged scene",
                    {"relative_path": ref.relative_path},
                )

        _swap_scene_into_place(staging_dir, scene_dir)
    except GeometryError:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise GeometryError(
            ErrorCode.SCENE_GENERATION_FAILED,
            f"Scene generation failed: {exc}",
            {"error_type": type(exc).__name__},
        ) from exc

    # Sanity: bounds computed above are the exact room bounds.
    assert bounds.max_corner == (width_m, height_m, length_m)

    return RoomScene(
        room_id=room_id,
        dimensions=validated.dimensions,
        reference_measurement=validated.reference_measurement,
        wall_textures=wall_textures,
        glb=AssetRef(
            relative_path="scene/room.glb",
            url=f"/api/rooms/{room_id}/glb",
        ),
        glb_size_bytes=glb_size_bytes,
        generated_at=generated_at,
        warnings=warnings,
    )


# Convenience alias for callers that prefer the explicit name.
generate_room_scene = generate_scene
