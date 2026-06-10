#!/usr/bin/env python3
import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.roofline_mask_refine.config import DEFAULT_OUTPUT_ROOT, RefineConfig
from experiments.roofline_mask_refine.edge_matching import match_edges_to_rooflines
from experiments.roofline_mask_refine.geometry_utils import bbox, ensure_ccw, edges, transform_pixel_to_world, transform_world_to_pixel
from experiments.roofline_mask_refine.io_utils import (
    find_footprint_gpkg,
    line_feature,
    load_align,
    load_base_polygon_world,
    load_dom,
    polygon_feature,
    write_geojson,
    write_json,
    write_polygon_json,
    write_refined_gpkg_by_cloning_legacy,
)
from experiments.roofline_mask_refine.polygon_builder import build_polygon_from_supports
from experiments.roofline_mask_refine.roofline_loader import load_rooflines
from experiments.roofline_mask_refine.synthetic_line import build_synthetic_supports
from experiments.roofline_mask_refine.validation import apply_global_fallback_if_needed
from experiments.roofline_mask_refine.visualization import write_diagnostics


ARCHIVED_RAW_MACRO_MESSAGE = (
    "raw_macro mode has been archived under "
    "experiments/roofline_mask_refine_archived/raw_macro_experiment and is no longer part of the main pipeline."
)


def parse_args():
    parser = argparse.ArgumentParser(description="Regularized-base RoofMapNet roofprint refinement.")
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--instance-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--roofline-npz", type=Path, help="Manually specified RoofMapNet NPZ with lines_raw/score_raw.")
    parser.add_argument("--npz-dir", type=Path, help="Directory containing {instance_id}.npz.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--min-roofline-score", type=float, default=None)
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--base-footprint-mode", default="regularized", help="Only 'regularized' is active; raw_macro is archived.")
    return parser.parse_args()


def _edge_support_records(supports):
    records = []
    for item in supports:
        records.append(
            {
                "edge_index": item.get("edge_index"),
                "source": item.get("source"),
                "matched_roofline_index": item.get("matched_roofline_index"),
                "angle_diff_deg": item.get("angle_diff_deg"),
                "normal_distance_px": item.get("normal_distance_px"),
                "overlap_ratio": item.get("overlap_ratio"),
                "projection_gap_px": item.get("projection_gap_px"),
                "final_score": item.get("final_score"),
                "reject_reason": item.get("reject_reason"),
                "vertex_shift_px": item.get("expected_vertex_shift_px"),
                "synthetic_shift_px": item.get("synthetic_shift_px"),
                "support_line": item.get("support_line"),
            }
        )
    return records


def _prepare_output_dir(out_dir: Path, overwrite: bool):
    if overwrite and out_dir.exists():
        for child in out_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)


def _validate_mode(mode: str) -> None:
    if mode != "regularized":
        raise ValueError(ARCHIVED_RAW_MACRO_MESSAGE)


def process_instance(args):
    _validate_mode(str(getattr(args, "base_footprint_mode", "regularized") or "regularized"))
    cfg = RefineConfig()
    if args.min_roofline_score is not None or args.max_lines is not None:
        cfg = RefineConfig(
            min_roofline_score=cfg.min_roofline_score if args.min_roofline_score is None else args.min_roofline_score,
            max_lines=cfg.max_lines if args.max_lines is None else args.max_lines,
        )

    out_dir = args.output_dir or (DEFAULT_OUTPUT_ROOT / args.instance_id)
    _prepare_output_dir(out_dir, args.overwrite)

    dom_path, dom_image = load_dom(args.instance_dir)
    align = load_align(args.instance_dir)
    base_info = load_base_polygon_world(args.instance_dir)
    base_world = ensure_ccw(base_info["points_world"])
    base_pixel = ensure_ccw(transform_world_to_pixel(base_world, align))

    rooflines, roofline_info = load_rooflines(
        args.instance_id,
        roofline_npz=args.roofline_npz,
        npz_dir=args.npz_dir,
        min_score=cfg.min_roofline_score,
        max_lines=cfg.max_lines,
        config=cfg,
    )

    edge_matches = match_edges_to_rooflines(base_pixel, rooflines, cfg)
    supports = build_synthetic_supports(base_pixel, edge_matches, cfg)
    candidate_pixel, supports, build_report = build_polygon_from_supports(base_pixel, supports, cfg)
    final_pixel, validation_report = apply_global_fallback_if_needed(base_pixel, candidate_pixel, cfg)
    used_global_fallback = bool(build_report.get("used_global_fallback") or validation_report.get("used_global_fallback", False))
    if used_global_fallback:
        for item in supports:
            if item.get("source") != "regularized":
                item["fallback_note"] = validation_report.get("global_fallback_reason") or "build_failed"

    refined_world = transform_pixel_to_world(final_pixel, align)
    base_features = [polygon_feature(base_world, {"instance_id": args.instance_id, "source": "base_roofprint", "coordinate_type": "world_xy"})]
    refined_features = [
        polygon_feature(refined_world, {"instance_id": args.instance_id, "source": "refined_roofprint", "coordinate_type": "world_xy"})
    ]
    roofline_features = [
        line_feature(line["points"], {"instance_id": args.instance_id, "source": "roofmapnet_all", "score": line["score"], "coordinate_type": "dom_pixel"})
        for line in rooflines
    ]
    support_features = [
        line_feature(item["support_line"], {"instance_id": args.instance_id, "source": item["source"], "edge_index": item["edge_index"], "coordinate_type": "dom_pixel"})
        for item in supports
    ]

    write_geojson(out_dir / "base_roofprint.geojson", base_features)
    write_geojson(out_dir / "refined_roofprint.geojson", refined_features)
    write_geojson(out_dir / "rooflines_all.geojson", roofline_features)
    write_geojson(out_dir / "support_lines.geojson", support_features)
    write_polygon_json(out_dir / "refined_roofprint.json", refined_world, {"instance_id": args.instance_id, "source": "refined_roofprint"})
    legacy_gpkg_path = find_footprint_gpkg(args.instance_dir)
    if legacy_gpkg_path is None:
        raise FileNotFoundError(f"Non-empty legacy footprint.gpkg not found under {args.instance_dir}")
    gpkg_clone_info = write_refined_gpkg_by_cloning_legacy(legacy_gpkg_path, refined_world, out_dir / "refined_roofprint.gpkg")

    edge_records = _edge_support_records(supports)
    write_json(out_dir / "edge_supports.json", edge_records)

    num_roofline = sum(1 for s in supports if s["source"] == "roofline")
    num_synthetic = sum(1 for s in supports if s["source"].startswith("synthetic"))
    num_regularized = sum(1 for s in supports if s["source"] == "regularized")
    summary = {
        "instance_id": args.instance_id,
        "base_footprint_mode": "regularized",
        "base_footprint_path": base_info["source_path"],
        "base_was_regularized": True,
        "num_edges": len(edges(base_pixel)),
        "num_roofline_edges": int(num_roofline),
        "num_synthetic_edges": int(num_synthetic),
        "num_regularized_edges": int(num_regularized),
        "polygon_valid": bool(validation_report["polygon_valid"]),
        "used_global_fallback": used_global_fallback,
        "area_base": validation_report["area_base"],
        "area_refined": validation_report["area_refined"],
        "area_change_ratio": validation_report["area_change_ratio"],
        "base_refined_iou": validation_report["base_refined_iou"],
        "max_vertex_shift_px": validation_report["max_vertex_shift_px"],
        "validation_failures": validation_report.get("validation_failures", []),
        "global_fallback_reason": validation_report.get("global_fallback_reason"),
        "dom_image": str(dom_path),
        "base_source_path": base_info["source_path"],
        "base_source_type": base_info["source_type"],
        "source_npz_path": roofline_info["source_npz_path"],
        "input_roofline_count": roofline_info["num_lines_after_dedup"],
        "build_warnings": build_report.get("warnings", []),
        "output_gpkg": str(out_dir / "refined_roofprint.gpkg"),
        "coordinate_mode": "world_xy_output",
        "base_world_bounds": list(bbox(base_world)),
        "refined_world_bounds": list(bbox(refined_world)),
        "legacy_gpkg_path": gpkg_clone_info["legacy_gpkg_path"],
        "legacy_layer_name": gpkg_clone_info["legacy_layer_name"],
        "output_layer_name": gpkg_clone_info["output_layer_name"],
        "legacy_crs": gpkg_clone_info["legacy_crs"],
        "output_crs": gpkg_clone_info["output_crs"],
        "output_gpkg_cloned_from_legacy": gpkg_clone_info["output_gpkg_cloned_from_legacy"],
        "legacy_fields": gpkg_clone_info["legacy_fields"],
        "output_fields": gpkg_clone_info["output_fields"],
        "gpkg_layer_schema_fields_match": gpkg_clone_info["legacy_fields"] == gpkg_clone_info["output_fields"],
        "gpkg_layer_name_match": gpkg_clone_info["legacy_layer_name"] == gpkg_clone_info["output_layer_name"],
        "gpkg_crs_match": gpkg_clone_info["legacy_crs"] == gpkg_clone_info["output_crs"],
    }
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "roofline_source_info.json", roofline_info)

    write_diagnostics(out_dir, dom_image, base_pixel, final_pixel, rooflines, supports, cfg)
    shutil.copyfile(out_dir / "support_lines.png", out_dir / "edge_matching.png")
    return summary


def main():
    args = parse_args()
    summary = process_instance(args)
    write_json(Path(args.output_dir or (DEFAULT_OUTPUT_ROOT / args.instance_id)) / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
