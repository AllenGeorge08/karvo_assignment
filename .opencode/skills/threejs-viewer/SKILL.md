
---
name: threejs-viewer
description: React, Three.js, React Three Fiber, GLB loading, room inspection, measurement overlays and floor-plan visualization.
---

# Three.js Viewer Skill

## Objective
Build an interactive room inspection experience.

## Stack
- React
- TypeScript
- Vite
- Three.js
- React Three Fiber
- Drei

## Implementation rules
1. Build a clean upload experience.
2. Display processing states.
3. Provide a dimension confirmation form.
4. Load GLB assets dynamically.
5. Implement orbit and zoom controls.
6. Display measurement annotations.
7. Provide a simple 2D floor plan.
8. Show panorama when available.
9. Display measurement provenance.
10. Support GLB download.

## Rendering rules
- Respect actual mesh dimensions.
- Keep model proportions correct.
- Use appropriate lighting.
- Avoid hardcoded room measurements.
- Handle loading and rendering errors.

## API integration
Use the shared backend contracts.
Keep API calls outside presentation components.

## Testing
Test GLB loading, dimensions, camera controls,
upload states and API failure states.
