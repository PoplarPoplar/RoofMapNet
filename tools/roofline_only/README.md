# Roofline-only Roofprint Experimental Pipeline

This is a research pipeline, not the current default production workflow.

## Pipeline

```text
DOM -> RoofMapNet roofline -> merge/snap/bridge/extend -> polygonize -> outer footprint selection
```

## Current Findings

- The pipeline can produce local closed structures.
- Pure roofline-only reconstruction is not stable enough for the outermost roofprint.
- Known failure modes include local loops, disconnected graphs, and polygonize failures.
- Keep this route for research and comparison only.

## Main Entrypoints

- `prepare_relaxed_roofline_candidates.py`
- `build_roofprint_from_rooflines.py`

## Main Output

```text
/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_only_roofprint
```

## Recommended Status

```text
research_only = true
default_pipeline = false
```
