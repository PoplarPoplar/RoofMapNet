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
from roofmapnet.mask_roofline_refine.geojson_io import match_features, polygon_feature, roofline_features, write_features
from roofmapnet.mask_roofline_refine.mask_polygon import load_mask_polygon
from roofmapnet.mask_roofline_refine.roofline_loader import RELAXED_NPZ_DIR, load_rooflines
from roofmapnet.mask_roofline_refine.roofprint_refine import refine_mask_polygon_with_rooflines
from roofmapnet.mask_roofline_refine.roofprint_regularize import regularize_roofprint
from roofmapnet.mask_roofline_refine.scoring import score_refined_roofprint

INSTANCES_ROOT = Path(
    "/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/"
    "gongan_instance_parts_dom_sam_proxy_v1/instances"
)
OUTPUT_ROOT = Path("/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine/results")


def parse_args():
    parser = argparse.ArgumentParser(description="Refine mask roofprints with filtered RoofMapNet rooflines.")
    parser.add_argument("--instance-ids", nargs="+", default=["instance_001", "instance_004", "instance_009"])
    parser.add_argument("--instance-json", type=Path)
    parser.add_argument("--instances-root", type=Path, default=INSTANCES_ROOT)
    parser.add_argument("--npz-dir", type=Path, default=RELAXED_NPZ_DIR)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--min-roofline-score", type=float, default=0.20)
    parser.add_argument("--max-lines", type=int, default=300)
    parser.add_argument("--max-boundary-dist", type=float, default=15.0)
    parser.add_argument("--max-snap-dist", type=float, default=15.0)
    parser.add_argument("--max-angle-diff", type=float, default=20.0)
    parser.add_argument("--min-overlap-ratio", type=float, default=0.25)
    parser.add_argument("--max-vertex-shift", type=float, default=20.0)
    return parser.parse_args()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def _instance_ids(args):
    if not args.instance_json:
        return args.instance_ids
    data = json.load(open(args.instance_json, encoding="utf-8"))
    return data["selected_instances"] if isinstance(data, dict) else data


def _write_empty_outputs(out_dir):
    for name in (
        "mask_roofprint.geojson",
        "boundary_roofline_candidates.geojson",
        "internal_rooflines.geojson",
        "outside_noise_rooflines.geojson",
        "edge_matches.geojson",
        "refined_roofprint_raw.geojson",
        "refined_roofprint_regularized.geojson",
        "mask_roofline_refine_overlay.geojson",
    ):
        write_features(out_dir / name, [])


def process_instance(args, instance_id):
    out_dir = args.output_root / instance_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_polygon, mask_binary, mask_report = load_mask_polygon(args.instances_root, instance_id)
    write_json(out_dir / "mask_polygon_report.json", mask_report)
    if mask_polygon is None:
        _write_empty_outputs(out_dir)
        skip_reason = ", ".join(mask_report["warnings"])
        write_json(
            out_dir / "source_info.json",
            {
                "generation_method": "mask_guided_roofline_refinement",
                "mask_used_for_generation": True,
                "mask_used_for_boundary_selection": True,
                "min_roofline_score": float(args.min_roofline_score),
                "max_lines": int(args.max_lines),
                "skipped": True,
                "skip_reason": skip_reason,
            },
        )
        write_json(
            out_dir / "edge_matching_report.json",
            {"num_mask_edges": 0, "num_matched_edges": 0, "num_unmatched_edges": 0, "used_roofline_ids": [], "skipped": True},
        )
        write_json(
            out_dir / "refinement_report.json",
            {"num_edges_total": 0, "num_edges_refined": 0, "num_edges_preserved": 0, "used_roofline_ids": [], "fallback_used": True, "warnings": mask_report["warnings"]},
        )
        result = {"instance_id": instance_id, "mask_valid": False, "warnings": mask_report["warnings"]}
        write_json(out_dir / "refine_score_report.json", result)
        return result

    rooflines, source_info = load_rooflines(
        instance_id,
        npz_dir=args.npz_dir,
        min_score=args.min_roofline_score,
        max_lines=args.max_lines,
    )
    selected = select_boundary_rooflines(
        rooflines,
        [line["score"] for line in rooflines],
        mask_polygon,
        mask_binary,
        min_score=args.min_roofline_score,
        max_boundary_dist=args.max_boundary_dist,
    )
    boundary = [line for line in selected if line["candidate_role"] == "boundary_roofline_candidate"]
    internal = [line for line in selected if line["candidate_role"] == "internal_roofline_candidate"]
    outside = [line for line in selected if line["candidate_role"] == "outside_noise"]
    matches, matching_report = match_mask_edges_to_rooflines(
        mask_polygon,
        boundary,
        [line["score"] for line in boundary],
        max_snap_dist=args.max_snap_dist,
        max_angle_diff=args.max_angle_diff,
        min_overlap_ratio=args.min_overlap_ratio,
        min_roofline_score=args.min_roofline_score,
    )
    refined_raw, refinement_report = refine_mask_polygon_with_rooflines(
        mask_polygon,
        matches,
        max_vertex_shift=args.max_vertex_shift,
    )
    refined_regularized = regularize_roofprint(refined_raw)
    raw_score = score_refined_roofprint(mask_polygon, refined_raw, boundary, refinement_report)
    regularized_score = score_refined_roofprint(mask_polygon, refined_regularized, boundary, refinement_report)
    score_report = {
        "generation_method": "mask_guided_roofline_refinement",
        "mask": {"area": float(mask_polygon.area), "valid": bool(mask_polygon.is_valid)},
        "refined_raw": raw_score,
        "refined_regularized": regularized_score,
    }

    mask_features = [polygon_feature(mask_polygon, instance_id, "mask_roofprint")]
    boundary_features = roofline_features(boundary, instance_id)
    internal_features = roofline_features(internal, instance_id)
    outside_features = roofline_features(outside, instance_id)
    matching_features = match_features(matches, instance_id)
    raw_features = [polygon_feature(refined_raw, instance_id, "refined_roofprint_raw")]
    regularized_features = [polygon_feature(refined_regularized, instance_id, "refined_roofprint_regularized")]
    write_features(out_dir / "mask_roofprint.geojson", mask_features)
    write_features(out_dir / "boundary_roofline_candidates.geojson", boundary_features)
    write_features(out_dir / "internal_rooflines.geojson", internal_features)
    write_features(out_dir / "outside_noise_rooflines.geojson", outside_features)
    write_features(out_dir / "edge_matches.geojson", matching_features)
    write_features(out_dir / "refined_roofprint_raw.geojson", raw_features)
    write_features(out_dir / "refined_roofprint_regularized.geojson", regularized_features)
    write_features(
        out_dir / "mask_roofline_refine_overlay.geojson",
        mask_features + boundary_features + internal_features + outside_features + matching_features + raw_features + regularized_features,
    )
    write_json(out_dir / "source_info.json", source_info)
    write_json(out_dir / "edge_matching_report.json", matching_report)
    write_json(out_dir / "refinement_report.json", refinement_report)
    write_json(out_dir / "refine_score_report.json", score_report)
    return {
        "instance_id": instance_id,
        "mask_valid": True,
        "mask_source_type": mask_report["mask_source_type"],
        "source_npz_path": source_info["source_npz_path"],
        "used_line_field": source_info["used_line_field"],
        "used_score_field": source_info["used_score_field"],
        "input_rooflines": len(rooflines),
        "boundary_roofline_candidates": len(boundary),
        "matched_edges": matching_report["num_matched_edges"],
        "refined_edge_ratio": regularized_score["refined_edge_ratio"],
        "area_change_ratio": regularized_score["area_change_ratio"],
        "roofline_support_ratio": regularized_score["roofline_support_ratio"],
        "warnings": regularized_score["warnings"] + refinement_report["warnings"],
        "output_dir": str(out_dir),
    }


def main():
    args = parse_args()
    summary = []
    for instance_id in _instance_ids(args):
        print(f"Processing {instance_id}...")
        try:
            summary.append(process_instance(args, instance_id))
        except Exception as exc:
            summary.append({"instance_id": instance_id, "mask_valid": False, "warnings": [str(exc)]})
    write_json(args.output_root / "mask_roofline_refine_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
