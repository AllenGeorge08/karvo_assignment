
---
name: room-geometry
description: Rectangular room geometry, assisted metric calibration, coordinate systems, Trimesh mesh construction and GLB export.
---

# Room Geometry Skill

## Objective
Generate a dimensioned rectangular room mesh.

## Stack
- Python
- NumPy
- Trimesh
- Pydantic

## Coordinate convention
- X: room width
- Y: room height
- Z: room length
- Origin: floor-level room corner
- Internal units: meters

## Implementation rules
1. Validate all dimensions.
2. Accept user-confirmed width, length and height.
3. Maintain measurement provenance.
4. Create floor and ceiling surfaces.
5. Create four wall surfaces.
6. Support optional image textures.
7. Use neutral fallback materials.
8. Generate a GLB file.
9. Reload exported GLB to validate it.
10. Preserve dimension metadata.


## Measurement integrity
- Never infer absolute scale from image ratios alone.
- Never label user-entered measurements as vision-derived.
- Never invent confidence values.
- Keep estimated and verified dimensions distinct.

## Output
Return the agreed RoomScene schema.

## Testing
Test dimensions, invalid inputs, mesh bounds,
textures, GLB export and reload.
