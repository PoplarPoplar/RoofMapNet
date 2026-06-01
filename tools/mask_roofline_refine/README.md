# Mask-guided Roofline Refinement Pipeline

This is the recommended route for continued evaluation.

## Pipeline

```text
DOM/SAM mask -> rough roofprint
RoofMapNet roofline -> boundary support lines
mask main edges + support lines -> support-line refined roofprint
```

## V1 Baseline

- Entrypoint: `run_mask_roofline_refine.py`
- Method: match fragmented mask edges to rooflines and apply local shifts.
- Limitation: the result can continue to follow jagged mask boundaries.

## V2 Recommended

- Entrypoint: `run_mask_roofline_refine_v2.py`
- Method: cluster rooflines into support lines, match simplified mask main edges, and rebuild polygon edges from support lines.
- This is the current recommended entrypoint.

## Main Output

```text
/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2
```

## Recommended Status

```text
default_pipeline = run_mask_roofline_refine_v2.py
```

## QGIS Inspection Order

1. `mask_roofprint.geojson`
2. `boundary_roofline_candidates.geojson`
3. `support_lines.geojson`
4. `main_edges.geojson`
5. `support_edge_matches.geojson`
6. `old_edge_refined_roofprint.geojson`
7. `support_refined_roofprint.geojson`
8. `mask_roofline_refine_v2_overlay.geojson`
