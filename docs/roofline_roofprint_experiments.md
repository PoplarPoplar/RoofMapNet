# Roofline Roofprint Experiments

## Stable Baseline

- Branch: `feat/dom-pure-inference`
- Commit: `1106467367043fbbb4e0bd6c4868b96c99478bc8`

## Current Experimental Branch

- Branch: `feat/roofline-only-roofprint`

## Route 1: Roofline-only

Directories:

```text
roofmapnet/roofline_only/
tools/roofline_only/
```

Status: research only.

The route reconstructs roofprints from rooflines without using masks for polygon generation. It is useful for studying roofline topology, but it is not recommended as the current default pipeline because it can select local loops, retain disconnected graphs, or fail during polygonization.

## Route 2: Mask-guided Roofline Refinement

Directories:

```text
roofmapnet/mask_roofline_refine/
tools/mask_roofline_refine/
```

V1 baseline:

```text
run_mask_roofline_refine.py
```

V2 recommended:

```text
run_mask_roofline_refine_v2.py
```

V2 clusters filtered rooflines into boundary support lines, matches simplified mask main edges to those support lines, and rebuilds the polygon from supported edges.

## Output Directories

```text
roofline_only_roofprint   # roofline-only research outputs
mask_roofline_refine     # V1 baseline outputs
mask_roofline_refine_v2  # current recommended outputs
```

All paths are under:

```text
/media/liu/my_pssd/program/output/RoofMapNet/test
```

## Principles

- Do not use align JSON.
- Do not convert coordinates to world space.
- Use DOM pixel coordinates `[x, y]` for geometry and GeoJSON output.
- Convert RoofMapNet internal coordinates from `[y, x]` to `[x, y]`.
- Mask-guided refinement may use the mask to generate the initial polygon.
- Roofline-only reconstruction must not use a mask to generate the polygon.
