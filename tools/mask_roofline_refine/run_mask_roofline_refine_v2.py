#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roofmapnet.mask_roofline_refine.boundary_line_select import select_boundary_rooflines
from roofmapnet.mask_roofline_refine.edge_matching import match_mask_edges_to_rooflines
from roofmapnet.mask_roofline_refine.geojson_io import line_features, polygon_feature, roofline_features, write_features
from roofmapnet.mask_roofline_refine.mask_polygon import load_mask_polygon
from roofmapnet.mask_roofline_refine.roofline_loader import load_rooflines
from roofmapnet.mask_roofline_refine.roofprint_refine import refine_mask_polygon_with_rooflines
from roofmapnet.mask_roofline_refine.scoring import compare_old_and_support_refinement
from roofmapnet.mask_roofline_refine.support_edge_matching import match_mask_main_edges_to_support_lines
from roofmapnet.mask_roofline_refine.support_line_fit import fit_boundary_support_lines
from roofmapnet.mask_roofline_refine.support_polygon_refine import rebuild_polygon_with_support_lines
from tools.mask_roofline_refine.run_mask_roofline_refine import INSTANCES_ROOT, write_json

BATCH_NPZ_DIR = Path("/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/batch_rooflines/roofmapnet_outputs/npz")
OUTPUT_ROOT = Path("/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/results")


def parse_args():
    parser = argparse.ArgumentParser(description="Run mask-guided support-line roofprint refinement.")
    parser.add_argument("--instance-ids", nargs="+", default=["instance_001", "instance_004", "instance_009"])
    parser.add_argument("--instance-json", type=Path)
    parser.add_argument("--instances-root", type=Path, default=INSTANCES_ROOT)
    parser.add_argument("--npz-dir", type=Path, default=BATCH_NPZ_DIR)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--min-roofline-score", type=float, default=0.20)
    parser.add_argument("--max-lines", type=int, default=300)
    parser.add_argument("--max-boundary-dist", type=float, default=15.0)
    parser.add_argument("--support-angle-bin-size", type=float, default=10.0)
    parser.add_argument("--support-max-line-dist", type=float, default=10.0)
    parser.add_argument("--min-support-count", type=int, default=2)
    parser.add_argument("--min-total-support-length", type=float, default=20.0)
    parser.add_argument("--support-max-mean-boundary-dist", type=float, default=12.0)
    parser.add_argument("--min-outer-boundary-score", type=float, default=0.35)
    parser.add_argument("--simplify-tolerance", type=float, default=3.0)
    parser.add_argument("--min-main-edge-length", type=float, default=15.0)
    parser.add_argument("--max-snap-dist", type=float, default=18.0)
    parser.add_argument("--max-angle-diff", type=float, default=20.0)
    parser.add_argument("--max-vertex-shift", type=float, default=30.0)
    return parser.parse_args()


def _instance_ids(args):
    if args.instance_json is None:
        return args.instance_ids
    with open(args.instance_json, encoding="utf-8") as handle:
        data = json.load(handle)
    return data["selected_instances"] if isinstance(data, dict) else data


def _empty_outputs(out_dir):
    for name in (
        "mask_roofprint.geojson", "boundary_roofline_candidates.geojson", "support_lines.geojson",
        "main_edges.geojson", "support_edge_matches.geojson", "old_edge_refined_roofprint.geojson",
        "support_refined_roofprint.geojson", "mask_roofline_refine_v2_overlay.geojson",
    ):
        write_features(out_dir / name, [])


def _summary_metrics(args, instance_id, mask_valid, warnings, **overrides):
    metrics = {
        "instance_id": instance_id,
        "mask_valid": bool(mask_valid),
        "min_roofline_score": float(args.min_roofline_score),
        "max_lines": int(args.max_lines),
        "input_roofline_count_before_score_filter": 0,
        "input_roofline_count_after_score_filter": 0,
        "boundary_roofline_candidate_count": 0,
        "support_line_count": 0,
        "main_edge_count": 0,
        "matched_main_edge_count": 0,
        "matched_main_edge_ratio": 0.0,
        "support_line_alignment_score": 0.0,
        "roofline_support_ratio": 0.0,
        "area_change_ratio": 0.0,
        "valid": False,
        "warning_count": len(warnings),
        "warnings": list(warnings),
    }
    metrics.update(overrides)
    return metrics


def process_instance(args, instance_id):
    out_dir = args.output_root / instance_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_polygon, mask_binary, mask_report = load_mask_polygon(args.instances_root, instance_id)
    write_json(out_dir / "mask_polygon_report.json", mask_report)
    if mask_polygon is None:
        _empty_outputs(out_dir)
        result = _summary_metrics(args, instance_id, False, mask_report["warnings"])
        source_info = {
            "generation_method": "mask_guided_support_line_refinement",
            "mask_used_for_generation": True,
            "mask_used_for_boundary_selection": True,
            "coordinate_type": "dom_pixel",
            "skipped": True,
            **result,
        }
        write_json(out_dir / "source_info.json", source_info)
        for name in ("boundary_line_select_report.json", "support_line_report.json", "support_edge_matching_report.json", "support_polygon_refine_report.json"):
            write_json(out_dir / name, result)
        write_json(out_dir / "compare_refinement_report.json", result)
        return result

    rooflines, source_info = load_rooflines(instance_id, npz_dir=args.npz_dir, min_score=args.min_roofline_score, max_lines=args.max_lines)
    selected = select_boundary_rooflines(rooflines, [line["score"] for line in rooflines], mask_polygon, mask_binary, min_score=args.min_roofline_score, max_boundary_dist=args.max_boundary_dist)
    boundary = [line for line in selected if line["candidate_role"] == "boundary_roofline_candidate"]
    boundary_report = {"num_input_rooflines": len(rooflines), "num_boundary_roofline_candidates": len(boundary)}
    old_matches, old_matching_report = match_mask_edges_to_rooflines(mask_polygon, boundary, [line["score"] for line in boundary], max_snap_dist=args.max_snap_dist, max_angle_diff=args.max_angle_diff, min_roofline_score=args.min_roofline_score)
    old_polygon, old_report = refine_mask_polygon_with_rooflines(mask_polygon, old_matches, max_vertex_shift=args.max_vertex_shift)
    support_lines, support_report = fit_boundary_support_lines(boundary, mask_polygon, min_score=args.min_roofline_score, angle_bin_size=args.support_angle_bin_size, max_line_dist=args.support_max_line_dist, min_support_count=args.min_support_count, min_total_support_length=args.min_total_support_length, max_mean_boundary_dist=args.support_max_mean_boundary_dist, min_outer_boundary_score=args.min_outer_boundary_score)
    simplified, main_edges, support_matches, support_matching_report = match_mask_main_edges_to_support_lines(mask_polygon, support_lines, simplify_tolerance=args.simplify_tolerance, min_main_edge_length=args.min_main_edge_length, max_snap_dist=args.max_snap_dist, max_angle_diff=args.max_angle_diff)
    support_polygon, support_polygon_report = rebuild_polygon_with_support_lines(simplified, main_edges, support_matches, max_vertex_shift=args.max_vertex_shift)
    comparison = compare_old_and_support_refinement(mask_polygon, old_polygon, support_polygon, support_lines, boundary, support_matching_report["matched_main_edge_ratio"])
    support_metrics = comparison["support_refined"]
    warnings = comparison["warnings"] + support_polygon_report["warnings"]
    result = _summary_metrics(
        args,
        instance_id,
        True,
        warnings,
        input_roofline_count_before_score_filter=source_info["num_lines_before_score_filter"],
        input_roofline_count_after_score_filter=source_info["num_lines_after_score_filter"],
        boundary_roofline_candidate_count=len(boundary),
        support_line_count=len(support_lines),
        main_edge_count=len(main_edges),
        matched_main_edge_count=support_matching_report["num_matched_main_edges"],
        matched_main_edge_ratio=support_matching_report["matched_main_edge_ratio"],
        support_line_alignment_score=support_metrics["support_line_alignment_score"],
        roofline_support_ratio=support_metrics["roofline_support_ratio"],
        area_change_ratio=support_metrics["area_change_ratio"],
        valid=support_metrics["valid"],
        old_refined_edge_ratio=old_report["num_edges_refined"] / max(old_report["num_edges_total"], 1),
        mean_distance_to_support_lines=support_metrics["mean_distance_to_support_lines"],
        support_refined_straighter_than_old=comparison["support_refined_straighter_than_old"],
    )
    source_info.update(result)
    comparison.update(result)
    write_json(out_dir / "source_info.json", source_info)
    write_json(out_dir / "boundary_line_select_report.json", boundary_report)
    write_json(out_dir / "support_line_report.json", support_report)
    write_json(out_dir / "support_edge_matching_report.json", support_matching_report)
    write_json(out_dir / "support_polygon_refine_report.json", support_polygon_report)
    write_json(out_dir / "compare_refinement_report.json", comparison)
    mask_features = [polygon_feature(mask_polygon, instance_id, "mask_roofprint")]
    boundary_features = roofline_features(boundary, instance_id)
    support_features = line_features(support_lines, instance_id, "support_lines")
    main_edge_features = line_features(main_edges, instance_id, "main_edges")
    support_match_features = line_features(support_matches, instance_id, "support_edge_matches")
    old_features = [polygon_feature(old_polygon, instance_id, "old_edge_refined_roofprint")]
    support_polygon_features = [polygon_feature(support_polygon, instance_id, "support_refined_roofprint")]
    write_features(out_dir / "mask_roofprint.geojson", mask_features)
    write_features(out_dir / "boundary_roofline_candidates.geojson", boundary_features)
    write_features(out_dir / "support_lines.geojson", support_features)
    write_features(out_dir / "main_edges.geojson", main_edge_features)
    write_features(out_dir / "support_edge_matches.geojson", support_match_features)
    write_features(out_dir / "old_edge_refined_roofprint.geojson", old_features)
    write_features(out_dir / "support_refined_roofprint.geojson", support_polygon_features)
    write_features(out_dir / "mask_roofline_refine_v2_overlay.geojson", mask_features + boundary_features + support_features + main_edge_features + support_match_features + old_features + support_polygon_features)
    return result


def main():
    args = parse_args()
    summary = []
    for instance_id in _instance_ids(args):
        print(f"Processing {instance_id}...")
        try:
            summary.append(process_instance(args, instance_id))
        except Exception as exc:
            summary.append({"instance_id": instance_id, "mask_valid": False, "warnings": [str(exc)]})
    write_json(args.output_root / "mask_roofline_refine_v2_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
