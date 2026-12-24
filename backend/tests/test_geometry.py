"""Tests for RoomVision geometry, calibration and scene generation (synthetic data)."""

from __future__ import annotations

import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from pydantic import ValidationError

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas import (  # noqa: E402
    AssetRef,
    CalibrationRequest,
    DimensionAxis,
    DimensionMeasurement,
    ErrorCode,
    MeasurementSource,
    ReferenceMeasurement,
    RoomDimensions,
    VisualAssets,
    WallId,
    WallImageCandidate,
)
from app.services import geometry_estimator, scene_generator  # noqa: E402
from app.services.calibration import GeometryError, validate_calibration  # noqa: E402
from app.services.geometry_estimator import (  # noqa: E402
    compute_room_bounds,
    validate_dimension_value,
    validate_room_dimension_values,
)
from app.services.scene_generator import (  # noqa: E402
    build_surface_meshes,
    generate_scene,
    reload_and_validate_glb,
    validate_surface_orientation,
)

ROOM_ID = "room-geo-1"
FIXED_TIME = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
SURFACES = (
    WallId.FLOOR,
    WallId.CEILING,
    WallId.WALL_X_MIN,
    WallId.WALL_X_MAX,
    WallId.WALL_Z_MIN,
    WallId.WALL_Z_MAX,
)
EXPECTED_INWARD_NORMALS = {
    WallId.FLOOR: (0.0, 1.0, 0.0),
    WallId.CEILING: (0.0, -1.0, 0.0),
    WallId.WALL_X_MIN: (1.0, 0.0, 0.0),
    WallId.WALL_X_MAX: (-1.0, 0.0, 0.0),
    WallId.WALL_Z_MIN: (0.0, 0.0, 1.0),
    WallId.WALL_Z_MAX: (0.0, 0.0, -1.0),
}
SURFACE_PLANES = {
    # wall_id: (axis index, plane coordinate factory name)
    WallId.FLOOR: (1, "zero"),
    WallId.CEILING: (1, "height"),
    WallId.WALL_X_MIN: (0, "zero"),
    WallId.WALL_X_MAX: (0, "width"),
    WallId.WALL_Z_MIN: (2, "zero"),
    WallId.WALL_Z_MAX: (2, "length"),
}


def make_calibration(
    width: float = 3.0,
    length: float = 4.0,
    height: float = 2.5,
    *,
    width_source: MeasurementSource = MeasurementSource.USER_MEASURED,
    length_source: MeasurementSource = MeasurementSource.USER_CORRECTED,
    height_source: MeasurementSource = MeasurementSource.USER_MEASURED,
    reference: ReferenceMeasurement | None = None,
) -> CalibrationRequest:
    return CalibrationRequest(
        dimensions=RoomDimensions(
            width=DimensionMeasurement(
                value_m=width, source=width_source, note="width note"
            ),
            length=DimensionMeasurement(
                value_m=length, source=length_source, note="length note"
            ),
            height=DimensionMeasurement(
                value_m=height, source=height_source, note=None
            ),
        ),
        reference_measurement=reference,
    )


def write_image(path: Path, color: tuple[int, int, int] = (220, 40, 40)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color).save(path)


def make_visual_assets(
    root: Path,
    candidates: list[tuple[str, WallId | None, str]],
    *,
    available: bool = True,
) -> VisualAssets:
    wall_candidates = []
    for index, (candidate_id, wall, relative_path) in enumerate(candidates):
        wall_candidates.append(
            WallImageCandidate(
                candidate_id=candidate_id,
                frame_id=f"frame-{index}",
                wall=wall,
                image=AssetRef(
                    relative_path=relative_path,
                    url=f"/api/rooms/{ROOM_ID}/assets/{relative_path}",
                ),
            )
        )
    return VisualAssets(
        room_id=ROOM_ID,
        available=available,
        wall_candidates=wall_candidates,
    )


# ---------------------------------------------------------------------------
# Dimension validation and bounds
# ---------------------------------------------------------------------------
def test_valid_dimension_helpers_and_exact_bounds() -> None:
    assert validate_room_dimension_values(3.0, 4.0, 2.5) == (3.0, 4.0, 2.5)
    bounds = compute_room_bounds(3.0, 4.0, 2.5)
    assert bounds.min_corner == (0.0, 0.0, 0.0)
    # X = width, Y = height, Z = length.
    assert bounds.max_corner == (3.0, 2.5, 4.0)
    assert bounds.size == (3.0, 2.5, 4.0)


@pytest.mark.parametrize(
    "bad_value",
    [0, 0.0, -1, -0.001, float("nan"), float("inf"), float("-inf"), True, "3.0", None],
)
def test_invalid_dimension_values_rejected_with_error_code(bad_value: object) -> None:
    with pytest.raises(GeometryError) as exc_info:
        validate_dimension_value(bad_value, axis=DimensionAxis.WIDTH)
    assert exc_info.value.code == ErrorCode.INVALID_DIMENSIONS
    assert exc_info.value.to_error_detail().code == ErrorCode.INVALID_DIMENSIONS


def test_out_of_range_and_any_axis_invalid_dimension_rejected() -> None:
    with pytest.raises(GeometryError) as exc_info:
        validate_dimension_value(geometry_estimator.ROOM_MAX_DIMENSION_M + 1, axis="length")
    assert exc_info.value.code == ErrorCode.INVALID_DIMENSIONS
    with pytest.raises(GeometryError):
        validate_room_dimension_values(3.0, float("nan"), 2.5)
    with pytest.raises(GeometryError):
        validate_room_dimension_values(3.0, 4.0, 0.0)


def test_schema_rejects_nonpositive_and_nonfinite_dimensions() -> None:
    for bad in (0.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            DimensionMeasurement(
                value_m=bad, source=MeasurementSource.USER_MEASURED
            )


# ---------------------------------------------------------------------------
# Calibration validation and provenance
# ---------------------------------------------------------------------------
def test_calibration_validation_preserves_provenance_and_reference() -> None:
    reference = ReferenceMeasurement(
        axis=DimensionAxis.WIDTH,
        value_m=3.0,
        source=MeasurementSource.USER_MEASURED,
        label="measured tape width",
    )
    calibration = make_calibration(reference=reference)
    validated = validate_calibration(calibration)
    assert validated.width_m == 3.0
    assert validated.length_m == 4.0
    assert validated.height_m == 2.5
    assert validated.dimensions == calibration.dimensions
    assert validated.dimensions.width.source == MeasurementSource.USER_MEASURED
    assert validated.dimensions.length.source == MeasurementSource.USER_CORRECTED
    assert validated.dimensions.width.note == "width note"
    assert validated.reference_measurement == reference


def test_single_reference_measurement_is_not_extrapolated(tmp_path: Path) -> None:
    reference = ReferenceMeasurement(
        axis=DimensionAxis.WIDTH,
        value_m=7.5,  # deliberately different from stated width
        source=MeasurementSource.USER_CORRECTED,
        label="single reference",
    )
    calibration = make_calibration(width=3.0, length=4.0, height=2.5, reference=reference)
    validated = validate_calibration(calibration)
    assert validated.dimensions.width.value_m == 3.0
    assert validated.dimensions.length.value_m == 4.0
    assert validated.dimensions.height.value_m == 2.5
    assert validated.reference_measurement is not None
    assert validated.reference_measurement.value_m == 7.5

    scene = generate_scene(
        ROOM_ID, calibration, tmp_path, generated_at=FIXED_TIME
    )
    assert scene.reference_measurement == reference
    assert scene.dimensions.width.value_m == 3.0
    loaded = trimesh.load(tmp_path / "scene" / "room.glb", file_type="glb", force="scene")
    np.testing.assert_allclose(
        loaded.bounds, [[0, 0, 0], [3.0, 2.5, 4.0]], atol=1e-6
    )


def test_vision_estimated_calibration_dimensions_rejected() -> None:
    # Construction-time Pydantic enforcement.
    with pytest.raises(ValidationError):
        make_calibration(width_source=MeasurementSource.VISION_ESTIMATED)

    # Bypassed validation (e.g. persisted/model_construct object) is re-caught.
    bad_dimensions = RoomDimensions.model_construct(
        width=DimensionMeasurement.model_construct(
            value_m=3.0,
            source=MeasurementSource.VISION_ESTIMATED,
            note=None,
        ),
        length=DimensionMeasurement(
            value_m=4.0, source=MeasurementSource.USER_MEASURED
        ),
        height=DimensionMeasurement(
            value_m=2.5, source=MeasurementSource.USER_MEASURED
        ),
    )
    forged = CalibrationRequest.model_construct(
        dimensions=bad_dimensions, reference_measurement=None
    )
    with pytest.raises(GeometryError) as exc_info:
        validate_calibration(forged)
    assert exc_info.value.code == ErrorCode.INVALID_DIMENSIONS


def test_invalid_reference_source_rejected() -> None:
    with pytest.raises(ValidationError):
        ReferenceMeasurement(
            axis=DimensionAxis.HEIGHT,
            value_m=2.5,
            source=MeasurementSource.VISION_ESTIMATED,
        )

    bad_reference = ReferenceMeasurement.model_construct(
        axis=DimensionAxis.HEIGHT,
        value_m=2.5,
        source=MeasurementSource.VISION_ESTIMATED,
        label=None,
    )
    forged = CalibrationRequest.model_construct(
        dimensions=make_calibration().dimensions,
        reference_measurement=bad_reference,
    )
    with pytest.raises(GeometryError) as exc_info:
        validate_calibration(forged)
    assert exc_info.value.code == ErrorCode.INVALID_DIMENSIONS


def test_calibration_rejects_wrong_type_and_malformed_values() -> None:
    with pytest.raises(GeometryError) as exc_info:
        validate_calibration({"dimensions": {}})
    assert exc_info.value.code == ErrorCode.VALIDATION_ERROR

    forged = CalibrationRequest.model_construct(
        dimensions=RoomDimensions.model_construct(
            width=DimensionMeasurement.model_construct(
                value_m=float("nan"),
                source=MeasurementSource.USER_MEASURED,
                note=None,
            ),
            length=DimensionMeasurement(
                value_m=4.0, source=MeasurementSource.USER_MEASURED
            ),
            height=DimensionMeasurement(
                value_m=2.5, source=MeasurementSource.USER_MEASURED
            ),
        ),
        reference_measurement=None,
    )
    with pytest.raises(GeometryError) as exc_info:
        validate_calibration(forged)
    assert exc_info.value.code == ErrorCode.INVALID_DIMENSIONS


# ---------------------------------------------------------------------------
# Mesh geometry / coordinate convention
# ---------------------------------------------------------------------------
def test_surface_meshes_have_exact_bounds_and_inward_normals() -> None:
    width, length, height = 3.0, 4.0, 2.5
    meshes = build_surface_meshes(width, length, height)
    assert set(meshes) == set(SURFACES)
    center = np.array([width / 2, height / 2, length / 2])

    expected_areas = {
        WallId.FLOOR: width * length,
        WallId.CEILING: width * length,
        WallId.WALL_X_MIN: length * height,
        WallId.WALL_X_MAX: length * height,
        WallId.WALL_Z_MIN: width * height,
        WallId.WALL_Z_MAX: width * height,
    }
    for wall_id, mesh in meshes.items():
        assert pytest.approx(expected_areas[wall_id]) == mesh.area
        centroids = mesh.triangles_center
        for normal, centroid in zip(mesh.face_normals, centroids):
            # Normal points toward the room interior (away from center->point).
            assert float(np.dot(normal, centroid - center)) < 0.0
        material = mesh.visual.material
        assert getattr(material, "baseColorTexture", None) is None
        assert material.baseColorFactor is not None

    np.testing.assert_allclose(meshes[WallId.FLOOR].bounds, [[0, 0, 0], [width, 0, length]])
    np.testing.assert_allclose(meshes[WallId.CEILING].bounds, [[0, height, 0], [width, height, length]])
    np.testing.assert_allclose(meshes[WallId.WALL_X_MIN].bounds, [[0, 0, 0], [0, height, length]])
    np.testing.assert_allclose(meshes[WallId.WALL_X_MAX].bounds, [[width, 0, 0], [width, height, length]])
    np.testing.assert_allclose(meshes[WallId.WALL_Z_MIN].bounds, [[0, 0, 0], [width, height, 0]])
    np.testing.assert_allclose(meshes[WallId.WALL_Z_MAX].bounds, [[0, 0, length], [width, height, length]])


@pytest.mark.parametrize("wall_id", SURFACES)
def test_surface_face_winding_and_normals_match_inward_direction(
    wall_id: WallId,
) -> None:
    mesh = build_surface_meshes(3.0, 4.0, 2.5)[wall_id]
    expected = np.asarray(EXPECTED_INWARD_NORMALS[wall_id], dtype=float)
    assert mesh.is_winding_consistent

    # Raw triangle winding (counter-clockwise seen from inside the room) must
    # yield the same normal as Trimesh's derived face normals.
    triangles = mesh.vertices[mesh.faces]
    raw_normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    raw_unit = raw_normals / np.linalg.norm(raw_normals, axis=1, keepdims=True)
    np.testing.assert_allclose(raw_unit, np.tile(expected, (len(mesh.faces), 1)), atol=1e-9)
    np.testing.assert_allclose(
        mesh.face_normals,
        np.tile(expected, (len(mesh.faces), 1)),
        atol=1e-9,
    )


def test_floor_and_ceiling_normals_and_positions() -> None:
    width, length, height = 3.0, 4.0, 2.5
    meshes = build_surface_meshes(width, length, height)
    floor = meshes[WallId.FLOOR]
    ceiling = meshes[WallId.CEILING]

    np.testing.assert_allclose(floor.face_normals, [[0.0, 1.0, 0.0]] * 2, atol=1e-9)
    np.testing.assert_allclose(ceiling.face_normals, [[0.0, -1.0, 0.0]] * 2, atol=1e-9)
    np.testing.assert_allclose(floor.vertices[:, 1], 0.0, atol=1e-9)
    np.testing.assert_allclose(ceiling.vertices[:, 1], height, atol=1e-9)
    np.testing.assert_allclose(floor.bounds, [[0, 0, 0], [width, 0, length]])
    np.testing.assert_allclose(ceiling.bounds, [[0, height, 0], [width, height, length]])


@pytest.mark.parametrize(
    ("wall_id", "axis", "plane"),
    [
        (WallId.WALL_X_MIN, 0, 0.0),
        (WallId.WALL_X_MAX, 0, 3.0),
        (WallId.WALL_Z_MIN, 2, 0.0),
        (WallId.WALL_Z_MAX, 2, 4.0),
    ],
)
def test_wall_normals_and_plane_orientation(
    wall_id: WallId, axis: int, plane: float
) -> None:
    width, length, height = 3.0, 4.0, 2.5
    mesh = build_surface_meshes(width, length, height)[wall_id]
    expected = np.asarray(EXPECTED_INWARD_NORMALS[wall_id], dtype=float)
    np.testing.assert_allclose(mesh.face_normals, np.tile(expected, (2, 1)), atol=1e-9)
    np.testing.assert_allclose(mesh.vertices[:, axis], plane, atol=1e-9)
    assert mesh.is_winding_consistent
    # Each wall spans the full corresponding room extents.
    other_axes = [index for index in range(3) if index != axis]
    max_corner = (width, height, length)
    np.testing.assert_allclose(mesh.bounds[0, other_axes], [0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(
        mesh.bounds[1, other_axes],
        [max_corner[index] for index in other_axes],
        atol=1e-9,
    )


def test_all_surface_vertices_within_bounds_and_on_surface_planes() -> None:
    width, length, height = 3.0, 4.0, 2.5
    room_max = np.array([width, height, length], dtype=float)
    meshes = build_surface_meshes(width, length, height)
    plane_values = {
        "zero": 0.0,
        "width": width,
        "height": height,
        "length": length,
    }
    for wall_id, mesh in meshes.items():
        vertices = mesh.vertices
        assert np.all(vertices >= -1e-9)
        assert np.all(vertices <= room_max + 1e-9)
        axis, plane_name = SURFACE_PLANES[wall_id]
        np.testing.assert_allclose(vertices[:, axis], plane_values[plane_name], atol=1e-9)
    validate_surface_orientation(
        meshes, width_m=width, length_m=length, height_m=height
    )


def test_orientation_validation_catches_miswound_and_misoriented_surfaces() -> None:
    width, length, height = 3.0, 4.0, 2.5

    # Reversing floor winding flips its normal from +Y to -Y.
    meshes = build_surface_meshes(width, length, height)
    floor = meshes[WallId.FLOOR]
    meshes[WallId.FLOOR] = trimesh.Trimesh(
        vertices=floor.vertices.copy(),
        faces=floor.faces[:, ::-1].copy(),
        process=False,
    )
    with pytest.raises(GeometryError) as exc_info:
        validate_surface_orientation(
            meshes, width_m=width, length_m=length, height_m=height
        )
    assert exc_info.value.code == ErrorCode.SCENE_GENERATION_FAILED
    assert exc_info.value.details["wall_id"] == "floor"

    # Moving a wall off its plane (while keeping winding) must also be caught.
    meshes = build_surface_meshes(width, length, height)
    wall = meshes[WallId.WALL_X_MIN]
    meshes[WallId.WALL_X_MIN] = trimesh.Trimesh(
        vertices=wall.vertices + np.array([0.1, 0.0, 0.0]),
        faces=wall.faces.copy(),
        process=False,
    )
    with pytest.raises(GeometryError) as exc_info:
        validate_surface_orientation(
            meshes, width_m=width, length_m=length, height_m=height
        )
    assert exc_info.value.code == ErrorCode.SCENE_GENERATION_FAILED
    assert exc_info.value.details["wall_id"] == "wall_x_min"


def test_generate_scene_rejects_misoriented_mesh_before_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bad_build(width, length, height, *, textures=None):
        meshes = build_surface_meshes(width, length, height, textures=textures)
        ceiling = meshes[WallId.CEILING]
        meshes[WallId.CEILING] = trimesh.Trimesh(
            vertices=ceiling.vertices.copy(),
            faces=ceiling.faces[:, ::-1].copy(),
            process=False,
        )
        return meshes

    monkeypatch.setattr(scene_generator, "build_surface_meshes", bad_build)
    with pytest.raises(GeometryError) as exc_info:
        generate_scene(
            ROOM_ID, make_calibration(), tmp_path, generated_at=FIXED_TIME
        )
    assert exc_info.value.code == ErrorCode.SCENE_GENERATION_FAILED
    assert not (tmp_path / "scene").exists()
    assert list(tmp_path.glob(".scene-*")) == []


def test_reloaded_glb_preserves_normals_planes_and_winding(tmp_path: Path) -> None:
    width, length, height = 3.0, 4.0, 2.5
    generate_scene(
        ROOM_ID, make_calibration(width, length, height), tmp_path,
        generated_at=FIXED_TIME,
    )
    loaded = reload_and_validate_glb(
        tmp_path / "scene" / "room.glb",
        width_m=width, length_m=length, height_m=height,
    )
    reloaded_meshes = {
        WallId(name): geometry for name, geometry in loaded.geometry.items()
    }
    assert set(reloaded_meshes) == set(SURFACES)
    validate_surface_orientation(
        reloaded_meshes, width_m=width, length_m=length, height_m=height,
        tolerance=1e-5,
    )
    for wall_id, expected in EXPECTED_INWARD_NORMALS.items():
        mesh = reloaded_meshes[wall_id]
        assert mesh.is_winding_consistent
        np.testing.assert_allclose(
            mesh.face_normals,
            np.tile(np.asarray(expected, dtype=float), (len(mesh.faces), 1)),
            atol=1e-5,
        )


# ---------------------------------------------------------------------------
# Scene generation, fallback materials, textures and GLB export
# ---------------------------------------------------------------------------
def test_scene_generation_neutral_fallback_materials(tmp_path: Path) -> None:
    calibration = make_calibration()
    scene = generate_scene(ROOM_ID, calibration, tmp_path, generated_at=FIXED_TIME)

    assert scene.room_id == ROOM_ID
    assert scene.dimensions == calibration.dimensions
    assert scene.glb.relative_path == "scene/room.glb"
    assert scene.glb.url == f"/api/rooms/{ROOM_ID}/glb"
    assert scene.wall_textures == {}
    assert scene.generated_at == FIXED_TIME
    assert any(w.code == "TEXTURE_FALLBACK_USED" for w in scene.warnings)

    glb_path = tmp_path / "scene" / "room.glb"
    assert glb_path.is_file()
    assert scene.glb_size_bytes == glb_path.stat().st_size
    assert scene.glb_size_bytes > 0
    assert not (tmp_path / "scene" / "textures").exists()

    loaded = reload_and_validate_glb(
        glb_path, width_m=3.0, length_m=4.0, height_m=2.5
    )
    assert set(loaded.geometry) == {s.value for s in SURFACES}
    np.testing.assert_allclose(loaded.bounds, [[0, 0, 0], [3.0, 2.5, 4.0]], atol=1e-6)
    assert loaded.area == pytest.approx(2 * (3 * 4 + 3 * 2.5 + 4 * 2.5))
    for geometry in loaded.geometry.values():
        material = geometry.visual.material
        assert getattr(material, "baseColorTexture", None) is None
        assert material.baseColorFactor is not None


def test_unlabeled_wall_candidates_are_ignored_and_fallback_used(tmp_path: Path) -> None:
    write_image(tmp_path / "vision" / "candidate_0.jpg")
    write_image(tmp_path / "vision" / "candidate_1.png")
    visual_assets = make_visual_assets(
        tmp_path,
        [
            ("c0", None, "vision/candidate_0.jpg"),
            ("c1", None, "vision/candidate_1.png"),
        ],
    )
    scene = generate_scene(
        ROOM_ID, make_calibration(), tmp_path, visual_assets, generated_at=FIXED_TIME
    )
    assert scene.wall_textures == {}
    codes = [w.code for w in scene.warnings]
    assert "UNLABELED_WALL_CANDIDATES_IGNORED" in codes
    assert "TEXTURE_FALLBACK_USED" in codes
    assert not (tmp_path / "scene" / "textures").exists()
    loaded = trimesh.load(tmp_path / "scene" / "room.glb", file_type="glb", force="scene")
    assert set(loaded.geometry) == {s.value for s in SURFACES}
    for geometry in loaded.geometry.values():
        assert getattr(geometry.visual.material, "baseColorTexture", None) is None


def test_unavailable_visual_assets_use_neutral_fallback(tmp_path: Path) -> None:
    visual_assets = make_visual_assets(tmp_path, [], available=False)
    scene = generate_scene(
        ROOM_ID, make_calibration(), tmp_path, visual_assets, generated_at=FIXED_TIME
    )
    assert scene.wall_textures == {}
    assert any(w.code == "TEXTURE_FALLBACK_USED" for w in scene.warnings)
    assert reload_and_validate_glb(
        tmp_path / "scene" / "room.glb",
        width_m=3.0, length_m=4.0, height_m=2.5,
    ).area == pytest.approx(59.0)


def test_explicit_wall_texture_applied_copied_and_validated(tmp_path: Path) -> None:
    source_rel = "vision/wall_z.jpg"
    write_image(tmp_path / source_rel, color=(10, 200, 30))
    visual_assets = make_visual_assets(
        tmp_path, [("c1", WallId.WALL_Z_MAX, source_rel)]
    )
    scene = generate_scene(
        ROOM_ID, make_calibration(), tmp_path, visual_assets, generated_at=FIXED_TIME
    )

    assert set(scene.wall_textures) == {WallId.WALL_Z_MAX}
    ref = scene.wall_textures[WallId.WALL_Z_MAX]
    assert ref.relative_path == "scene/textures/wall_z_max.jpg"
    assert ref.url == f"/api/rooms/{ROOM_ID}/assets/scene/textures/wall_z_max.jpg"
    copied = tmp_path / ref.relative_path
    assert copied.is_file()
    assert copied.read_bytes() == (tmp_path / source_rel).read_bytes()
    # Original vision asset is left untouched.
    assert (tmp_path / source_rel).is_file()
    # Other surfaces still use neutral fallback.
    assert any(w.code == "TEXTURE_FALLBACK_USED" for w in scene.warnings)

    loaded = trimesh.load(tmp_path / "scene" / "room.glb", file_type="glb", force="scene")
    np.testing.assert_allclose(loaded.bounds, [[0, 0, 0], [3.0, 2.5, 4.0]], atol=1e-6)
    textured_material = loaded.geometry["wall_z_max"].visual.material
    assert getattr(textured_material, "baseColorTexture", None) is not None
    fallback_material = loaded.geometry["floor"].visual.material
    assert getattr(fallback_material, "baseColorTexture", None) is None


def test_missing_or_unreadable_texture_falls_back_without_failing(tmp_path: Path) -> None:
    # Missing file.
    visual_assets = make_visual_assets(
        tmp_path, [("c1", WallId.WALL_X_MIN, "vision/missing.jpg")]
    )
    scene = generate_scene(
        ROOM_ID, make_calibration(), tmp_path, visual_assets, generated_at=FIXED_TIME
    )
    assert scene.wall_textures == {}
    assert any(w.code == "TEXTURE_FALLBACK_USED" for w in scene.warnings)
    assert reload_and_validate_glb(
        tmp_path / "scene" / "room.glb",
        width_m=3.0, length_m=4.0, height_m=2.5,
    ).area == pytest.approx(59.0)

    # Unreadable (not an image) file.
    bad = tmp_path / "vision" / "bad.png"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"not an image")
    visual_assets = make_visual_assets(
        tmp_path, [("c2", WallId.WALL_X_MIN, "vision/bad.png")]
    )
    scene2 = generate_scene(
        ROOM_ID, make_calibration(), tmp_path, visual_assets, generated_at=FIXED_TIME
    )
    assert scene2.wall_textures == {}
    assert not (tmp_path / "scene" / "textures").exists()


def test_path_traversal_texture_asset_is_ignored(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-room-texture.png"
    write_image(outside)
    visual_assets = make_visual_assets(
        tmp_path,
        [("c1", WallId.WALL_X_MAX, "../outside-room-texture.png")],
    )
    scene = generate_scene(
        ROOM_ID, make_calibration(), tmp_path, visual_assets, generated_at=FIXED_TIME
    )
    assert scene.wall_textures == {}
    assert any(w.code == "TEXTURE_FALLBACK_USED" for w in scene.warnings)


def test_duplicate_wall_candidates_keep_first_deterministically(tmp_path: Path) -> None:
    write_image(tmp_path / "vision" / "a.jpg", color=(255, 0, 0))
    write_image(tmp_path / "vision" / "b.png", color=(0, 255, 0))
    visual_assets = make_visual_assets(
        tmp_path,
        [
            ("c1", WallId.WALL_X_MIN, "vision/a.jpg"),
            ("c2", WallId.WALL_X_MIN, "vision/b.png"),
        ],
    )
    scene = generate_scene(
        ROOM_ID, make_calibration(), tmp_path, visual_assets, generated_at=FIXED_TIME
    )
    assert scene.wall_textures[WallId.WALL_X_MIN].relative_path == (
        "scene/textures/wall_x_min.jpg"
    )
    assert any(w.code == "DUPLICATE_WALL_CANDIDATES_IGNORED" for w in scene.warnings)


def test_invalid_room_id_and_visual_assets_room_mismatch_rejected(tmp_path: Path) -> None:
    for bad_room_id in ("", "  ", "../escape", "a/b", "a\\b", "."):
        with pytest.raises(GeometryError) as exc_info:
            generate_scene(bad_room_id, make_calibration(), tmp_path)
        assert exc_info.value.code == ErrorCode.VALIDATION_ERROR

    visual_assets = VisualAssets(room_id="other-room", available=True)
    with pytest.raises(GeometryError) as exc_info:
        generate_scene(ROOM_ID, make_calibration(), tmp_path, visual_assets)
    assert exc_info.value.code == ErrorCode.VALIDATION_ERROR
    assert not (tmp_path / "scene").exists()


def test_generated_at_requires_timezone(tmp_path: Path) -> None:
    with pytest.raises(GeometryError) as exc_info:
        generate_scene(
            ROOM_ID,
            make_calibration(),
            tmp_path,
            generated_at=datetime(2026, 1, 1, 0, 0, 0),
        )
    assert exc_info.value.code == ErrorCode.VALIDATION_ERROR
    assert not (tmp_path / "scene").exists()


# ---------------------------------------------------------------------------
# Determinism, rerun safety and failure handling
# ---------------------------------------------------------------------------
def test_deterministic_scene_metadata_with_fixed_timestamp(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    calibration = make_calibration()
    scene_a = generate_scene(ROOM_ID, calibration, dir_a, generated_at=FIXED_TIME)
    scene_b = generate_scene(ROOM_ID, calibration, dir_b, generated_at=FIXED_TIME)
    assert scene_a == scene_b
    loaded_a = trimesh.load(dir_a / "scene" / "room.glb", file_type="glb", force="scene")
    loaded_b = trimesh.load(dir_b / "scene" / "room.glb", file_type="glb", force="scene")
    np.testing.assert_allclose(loaded_a.bounds, loaded_b.bounds)
    assert loaded_a.area == pytest.approx(loaded_b.area)


def test_rerun_replaces_scene_deterministically(tmp_path: Path) -> None:
    calibration = make_calibration()
    first = generate_scene(ROOM_ID, calibration, tmp_path, generated_at=FIXED_TIME)
    second = generate_scene(ROOM_ID, calibration, tmp_path, generated_at=FIXED_TIME)
    assert first == second
    assert reload_and_validate_glb(
        tmp_path / "scene" / "room.glb",
        width_m=3.0, length_m=4.0, height_m=2.5,
    ).area == pytest.approx(59.0)
    leftovers = list(tmp_path.glob(".scene-*"))
    assert leftovers == []


def test_failed_glb_export_preserves_previous_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calibration = make_calibration()
    first = generate_scene(ROOM_ID, calibration, tmp_path, generated_at=FIXED_TIME)
    glb_path = tmp_path / "scene" / "room.glb"
    old_bytes = glb_path.read_bytes()

    def boom(self, *args, **kwargs):
        raise RuntimeError("synthetic export failure")

    monkeypatch.setattr(trimesh.Scene, "export", boom)
    with pytest.raises(GeometryError) as exc_info:
        generate_scene(ROOM_ID, calibration, tmp_path, generated_at=FIXED_TIME)
    assert exc_info.value.code == ErrorCode.GLB_EXPORT_FAILED
    assert glb_path.read_bytes() == old_bytes
    assert first.glb_size_bytes == len(old_bytes)
    assert list(tmp_path.glob(".scene-staging-*")) == []
    assert list(tmp_path.glob(".scene-backup-*")) == []
    # Previous scene still reload-valid.
    reload_and_validate_glb(
        glb_path, width_m=3.0, length_m=4.0, height_m=2.5
    )


def test_corrupt_export_is_rejected_and_preserves_previous_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calibration = make_calibration()
    scene = generate_scene(ROOM_ID, calibration, tmp_path, generated_at=FIXED_TIME)
    glb_path = tmp_path / "scene" / "room.glb"
    old_bytes = glb_path.read_bytes()

    monkeypatch.setattr(trimesh.Scene, "export", lambda self, **kwargs: b"not a glb")
    with pytest.raises(GeometryError) as exc_info:
        generate_scene(ROOM_ID, calibration, tmp_path, generated_at=FIXED_TIME)
    assert exc_info.value.code == ErrorCode.GLB_EXPORT_FAILED
    assert glb_path.read_bytes() == old_bytes
    assert list(tmp_path.glob(".scene-staging-*")) == []
    assert scene.glb_size_bytes == len(old_bytes)


def test_failed_first_generation_leaves_no_scene_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trimesh.Scene, "export", lambda self, **kwargs: b"corrupt")
    with pytest.raises(GeometryError) as exc_info:
        generate_scene(ROOM_ID, make_calibration(), tmp_path, generated_at=FIXED_TIME)
    assert exc_info.value.code == ErrorCode.GLB_EXPORT_FAILED
    assert not (tmp_path / "scene").exists()
    assert list(tmp_path.glob(".scene-*")) == []


def test_reload_validation_rejects_wrong_dimensions(tmp_path: Path) -> None:
    generate_scene(ROOM_ID, make_calibration(), tmp_path, generated_at=FIXED_TIME)
    with pytest.raises(GeometryError) as exc_info:
        reload_and_validate_glb(
            tmp_path / "scene" / "room.glb",
            width_m=9.0, length_m=4.0, height_m=2.5,
        )
    assert exc_info.value.code == ErrorCode.GLB_EXPORT_FAILED


def test_generation_makes_no_network_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def deny_socket(*args, **kwargs):
        raise AssertionError("network access is not allowed during scene generation")

    monkeypatch.setattr(socket, "socket", deny_socket)
    monkeypatch.setattr(socket, "create_connection", deny_socket)
    scene = generate_scene(
        ROOM_ID, make_calibration(), tmp_path, generated_at=FIXED_TIME
    )
    assert scene.glb_size_bytes > 0
    reload_and_validate_glb(
        tmp_path / "scene" / "room.glb",
        width_m=3.0, length_m=4.0, height_m=2.5,
    )
