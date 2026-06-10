# Raw Mask Macro-Edge Experiment Archive

This directory archives the `raw_macro` ablation / failed experiment that was
temporarily implemented in `experiments/roofline_mask_refine`.

## What It Tried

Pipeline:

```text
raw DOM/SAM mask footprint
-> macro edge extraction
-> RoofMapNet edge-wise matching on macro edges
-> optional support-line dominant/orthogonal direction snap
-> refined_roofprint.gpkg
-> Roofer LoD2
```

Important archived files:

- `macro_edges.py`: raw polygon cleanup, Douglas-Peucker simplification,
  near-collinear merge, macro edge extraction, mask-fit fallback support lines.
- `direction_regularization.py`: support-line-level dominant/orthogonal snap.
- `run_refine_roofprint_snapshot.py`: snapshot of the mixed regularized/raw_macro
  CLI before cleanup.
- `config_snapshot.py`, `io_utils_snapshot.py`, `batch_run_snapshot.py`: snapshots
  containing raw_macro-related options/helpers.

## Why It Was Archived

The raw mask boundary has many jagged edges, local dents, and small protrusions.
Macro-edge segmentation was sensitive to simplification thresholds and could
produce unstable support-line topology. Some corners were not reliably kept at
90 degrees unless additional direction snapping was added, and that made the
experiment less direct and more parameter-sensitive.

Roofer input needs stable, regular, closed roofprints. The regularized legacy
footprint is currently a better base for the main roofprint refinement route.

## Current Main Route

The active main pipeline is:

```text
SAM3 / DOM legacy footprint
-> dominant-direction regularized footprint.gpkg as base
-> RoofMapNet edge-wise line replacement
-> synthetic fallback
-> refined_roofprint.gpkg
-> Roofer LoD2
```

`raw_macro` is intentionally not exposed by the main CLI.
