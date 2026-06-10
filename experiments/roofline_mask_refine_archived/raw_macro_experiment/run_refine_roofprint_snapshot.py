#!/usr/bin/env python3
import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.roofline_mask_refine.config import DEFAULT_OUTPUT_ROOT, RefineConfig
from experiments.roofline_mask_refine.direction_regularization import regularize_support_line_directions
from experiments.roofline_mask_refine.edge_matching import match_edges_to_rooflines
from experiments.roofline_mask_refine.geometry_utils import bbox, ensure_ccw, edges, polygon_area, polygon_iou, transform_pixel_to_world, transform_world_to_pixel
from experiments.roofline_mask_refine.io_utils import (
    find_footprint_gpkg,
    line_feature,
    load_align,
    load_base_polygon_world,
    load_raw_polygon_world,
    load_dom,
    polygon_feature,
    write_geojson,
    write_json,
    write_polygon_json,
    write_refined_gpkg_by_cloning_legacy,
)
from experiments.roofline_mask_refine.macro_edges import build_macro_supports, extract_macro_edges_from_raw_polygon
from experiments.roofline_mask_refine.polygon_builder import build_polygon_from_supports
from experiments.roofline_mask_refine.roofline_loader import load_rooflines
from experiments.roofline_mask_refine.synthetic_line import build_synthetic_supports
from experiments.roofline_mask_refine.validation import apply_global_fallback_if_needed
from experiments.roofline_mask_refine.visualization import write_diagnostics


def parse_args():
    parser = argparse.ArgumentParser(description="Mask-first edge-wise RoofMapNet roofprint refinement.")
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--instance-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--roofline-npz", type=Path, help="Manually specified RoofMapNet NPZ with lines_raw/score_raw.")
    parser.add_argument("--npz-dir", type=Path, help="Directory containing {instance_id}.npz.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--min-roofline-score", type=float, default=None)
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--base-footprint-mode", choices=["regularized", "raw_macro"], default="regularized")
    parser.add_argument("--direction-regularize", choices=["none", "dominant_orthogonal"], default="none")
    return parser.parse_args()


def _edge_support_records(supports):
    records = []
    extra_keys = (
        "macro_edge_index",
        "macro_edge",
        "macro_raw_point_count",
        "mask_fit_line",
        "mask_fit_rms_px",
        "mask_fit_reliable",
        "dominant_soft_prior_used",
        "dominant_soft_prior_target_deg",
        "direction_snapped",
        "direction_snap_target_deg",
        "angle_before_deg",
        "angle_after_deg",
        "direction_snap_angle_diff_deg",
        "support_line_before_direction_regularization",
        "source_before_global_fallback",
    )
    for item in supports:
        row = {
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
        for key in extra_keys:
            if key in item:
                row[key] = item.get(key)
        records.append(row)
    return records


def _prepare_output_dir(out_dir: Path, overwrite: bool):
    if overwrite and out_dir.exists():
        for child in out_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)


def process_instance(args):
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

    rooflines, roofline_info = load_rooflines(
        args.instance_id,
        roofline_npz=args.roofline_npz,
        npz_dir=args.npz_dir,
        min_score=cfg.min_roofline_score,
        max_lines=cfg.max_lines,
        config=cfg,
    )

    macro_report = {}
    raw_world = None
    if args.base_footprint_mode == "raw_macro":
        raw_info = load_raw_polygon_world(args.instance_dir)
        raw_world = ensure_ccw(raw_info["points_world"])
        raw_pixel = ensure_ccw(transform_world_to_pixel(raw_world, align))
        macro = extract_macro_edges_from_raw_polygon(raw_pixel, rooflines_pixel=rooflines, config=cfg)
        base_pixel = ensure_ccw(macro["macro_polygon"])
        base_world = ensure_ccw(transform_pixel_to_world(base_pixel, align))
        base_info = {
            "points_world": base_world,
            "source_path": raw_info["source_path"],
            "source_type": raw_info["source_type"],
            "base_was_regularized": raw_info.get("base_was_regularized", False),
        }
        macro_report = dict(macro["report"])
        edge_matches = match_edges_to_rooflines(base_pixel, rooflines, cfg)
        supports = build_macro_supports(edge_matches, macro["macro_edges"])
    else:
        base_info = load_base_polygon_world(args.instance_dir)
        base_world = ensure_ccw(base_info["points_world"])
        base_pixel = ensure_ccw(transform_world_to_pixel(base_world, align))
        # 每条 base edge 独立从所有 RoofMapNet lines 中找最佳候选；不做全局外边界强过滤。
        edge_matches = match_edges_to_rooflines(base_pixel, rooflines, cfg)
        supports = build_synthetic_supports(base_pixel, edge_matches, cfg)

    unsnapped_supports = [dict(item) for item in supports]
    candidate_pixel, supports, build_report = build_polygon_from_supports(base_pixel, supports, cfg)
    if args.base_footprint_mode == "raw_macro":
        for item in supports:
            if item.get("source") == "regularized":
                item["source"] = "regularized_fallback"
    final_pixel, validation_report = apply_global_fallback_if_needed(base_pixel, candidate_pixel, cfg)
    used_global_fallback = bool(build_report.get("used_global_fallback") or validation_report.get("used_global_fallback", False))

    direction_report = {
        "direction_regularization_mode": args.direction_regularize,
        "dominant_angle_deg": macro_report.get("dominant_angle_deg"),
        "num_direction_snapped_edges": 0,
        "direction_snap_records": [],
        "polygon_valid_after_snap": None,
    }
    if args.base_footprint_mode == "raw_macro" and args.direction_regularize == "dominant_orthogonal":
        snapped_supports, snap_report = regularize_support_line_directions(
            unsnapped_supports,
            macro_report.get("dominant_angle_deg"),
            cfg,
        )
        snapped_candidate, snapped_supports, snapped_build_report = build_polygon_from_supports(base_pixel, snapped_supports, cfg)
        if args.base_footprint_mode == "raw_macro":
            for item in snapped_supports:
                if item.get("source") == "regularized":
                    item["source"] = "regularized_fallback"
        snapped_final, snapped_validation = apply_global_fallback_if_needed(base_pixel, snapped_candidate, cfg)
        snap_valid = bool(snapped_validation.get("polygon_valid") and not snapped_validation.get("used_global_fallback", False))
        direction_report.update(snap_report)
        direction_report["polygon_valid_after_snap"] = snap_valid
        direction_report["snap_validation_failures"] = snapped_validation.get("validation_failures", [])
        direction_report["snap_build_warnings"] = snapped_build_report.get("warnings", [])
        if snap_valid:
            supports = snapped_supports
            build_report = snapped_build_report
            final_pixel = snapped_final
            validation_report = snapped_validation
            used_global_fallback = False
        else:
            direction_report["fallback_to_unsnapped_raw_macro"] = True

    if used_global_fallback:
        for item in supports:
            item["source_before_global_fallback"] = item.get("source")
            item["source"] = "global_fallback"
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

    if raw_world is not None:
        write_geojson(out_dir / "raw_roofprint.geojson", [polygon_feature(raw_world, {"instance_id": args.instance_id, "source": "raw_roofprint", "coordinate_type": "world_xy"})])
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
    num_macro_mask_fit = sum(1 for s in supports if s["source"] == "macro_mask_fit")
    num_macro_synthetic = sum(1 for s in supports if s["source"] == "macro_synthetic")
    num_regularized = sum(1 for s in supports if s["source"] in ("regularized", "regularized_fallback"))
    summary = {
        "instance_id": args.instance_id,
        "base_footprint_mode": args.base_footprint_mode,
        "base_footprint_path": base_info["source_path"],
        "base_was_regularized": bool(base_info.get("base_was_regularized", args.base_footprint_mode == "regularized")),
        "raw_num_vertices": macro_report.get("raw_num_vertices", 0),
        "macro_num_edges": macro_report.get("macro_num_edges", 0),
        "macro_simplify_tolerance_px": macro_report.get("macro_simplify_tolerance_px", 0),
        "macro_area_change_ratio": macro_report.get("macro_area_change_ratio", 0),
        "macro_raw_iou": macro_report.get("macro_raw_iou", 0),
        "dominant_direction_used": bool(macro_report.get("dominant_direction_used", False)),
        "dominant_angle_deg": direction_report.get("dominant_angle_deg"),
        "dominant_direction_mode": macro_report.get("dominant_direction_mode", "not_used"),
        "direction_regularization_mode": direction_report.get("direction_regularization_mode"),
        "num_direction_snapped_edges": direction_report.get("num_direction_snapped_edges", 0),
        "direction_snap_records": direction_report.get("direction_snap_records", []),
        "polygon_valid_after_snap": direction_report.get("polygon_valid_after_snap"),
        "snap_validation_failures": direction_report.get("snap_validation_failures", []),
        "num_edges": len(edges(base_pixel)),
        "num_roofline_edges": int(num_roofline),
        "num_synthetic_edges": int(num_synthetic),
        "num_macro_mask_fit_edges": int(num_macro_mask_fit),
        "num_macro_synthetic_edges": int(num_macro_synthetic),
        "num_regularized_fallback_edges": int(num_regularized),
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
    # 用户要求 edge_matching.png；第一版用综合 support 图作为边级匹配诊断入口。
    shutil.copyfile(out_dir / "support_lines.png", out_dir / "edge_matching.png")
    return summary


def main():
    args = parse_args()
    summary = process_instance(args)
    write_json(Path(args.output_dir or (DEFAULT_OUTPUT_ROOT / args.instance_id)) / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
