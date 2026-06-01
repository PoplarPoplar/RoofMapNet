#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roofmapnet.roofline_only.candidate_filter import score_outer_boundary_likelihood
from roofmapnet.roofline_only.candidate_loader import load_roofline_candidates_from_npz
from roofmapnet.roofline_only.geojson_io import (
    candidate_features,
    graph_features,
    line_features,
    polygon_features,
    write_feature_collection,
)
from roofmapnet.roofline_only.line_closure import close_roofline_graph
from roofmapnet.roofline_only.outer_envelope import estimate_outer_envelope_from_rooflines
from roofmapnet.roofline_only.polygonize_rooflines import polygonize_closed_rooflines
from roofmapnet.roofline_only.roofprint_scoring import score_outer_footprint_polygon

RELAXED_NPZ_DIR = Path(
    "/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_only_roofprint/"
    "relaxed_inference/roofmapnet_outputs/npz"
)
EXISTING_NPZ_DIR = Path(
    "/media/liu/my_pssd/program/output/RoofMapNet/test/dom_test/geometry_compare/"
    "no_geometry/roofmapnet_outputs/npz"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Build roofline-only roofprints from RoofMapNet NPZ files.")
    parser.add_argument("--instance-ids", nargs="+", default=["instance_001", "instance_004", "instance_009"])
    parser.add_argument("--npz-dir", type=Path, default=None)
    parser.add_argument("--existing-npz-dir", type=Path, default=EXISTING_NPZ_DIR)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_only_roofprint/results"),
    )
    parser.add_argument("--prefer-raw", action="store_true")
    parser.add_argument("--min-score", type=float, default=0.05)
    parser.add_argument("--max-lines", type=int, default=500)
    parser.add_argument("--snap-dist", type=float, default=8.0)
    parser.add_argument("--bridge-gap", type=float, default=15.0)
    parser.add_argument("--max-extend-dist", type=float, default=20.0)
    parser.add_argument("--min-polygon-area", type=float, default=100.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--outer-envelope-buffer", type=float, default=8.0)
    parser.add_argument("--min-area-ratio-to-envelope", type=float, default=0.20)
    parser.add_argument("--min-bbox-coverage-ratio", type=float, default=0.30)
    parser.add_argument("--max-bridge-length-ratio", type=float, default=0.50)
    parser.add_argument("--mask-dir", type=Path, default=None)
    parser.add_argument("--use-mask-for-labeling", action="store_true")
    return parser.parse_args()


def _select_npz(instance_id, requested_npz_dir, existing_npz_dir):
    if requested_npz_dir is not None:
        p = requested_npz_dir / f"{instance_id}.npz"
        if p.exists():
            return p, requested_npz_dir == RELAXED_NPZ_DIR or "relaxed_inference" in str(requested_npz_dir)
        raise FileNotFoundError(f"Requested NPZ not found: {p}")
    relaxed = RELAXED_NPZ_DIR / f"{instance_id}.npz"
    if relaxed.exists():
        return relaxed, True
    existing = existing_npz_dir / f"{instance_id}.npz"
    if existing.exists():
        return existing, False
    raise FileNotFoundError(f"No NPZ found for {instance_id}: {relaxed} or {existing}")


def _read_mask(mask_dir, instance_id):
    if not mask_dir:
        return None
    for suffix in (".png", ".jpg", ".tif", ".tiff"):
        p = mask_dir / f"{instance_id}{suffix}"
        if p.exists():
            return str(p)
    return None


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _failure_reason(closure_report, polygonize_report, polygons):
    reasons = []
    if closure_report.get("num_open_endpoints_after", 0) > 0:
        reasons.append("open endpoints too many")
    if "closure relies too much on generated bridges" in closure_report.get("warnings", []):
        reasons.append("closure relies too much on bridges")
    if polygonize_report.get("failure_reason"):
        reasons.append(polygonize_report["failure_reason"])
    if not polygons and not polygonize_report.get("failure_reason"):
        reasons.append("all polygons too small")
    return reasons


def _candidate_points(candidates):
    points = []
    for candidate in candidates:
        p1, p2 = candidate["points"]
        points.extend([p1, p2, [(p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0]])
    return points


def _selection_report(scored_polygons, selected, envelope_report, closure_report):
    if selected:
        failure_reason = ""
    elif not scored_polygons:
        failure_reason = "no polygon candidates"
    elif all("rejected_by_bridge_ratio" in p.get("rejected_reason", "") for p in scored_polygons):
        failure_reason = "closure relies too much on bridges"
    elif closure_report.get("num_open_endpoints_after", 0) > 0:
        failure_reason = "no_outer_footprint_candidate; graph disconnected"
    else:
        failure_reason = "no_outer_footprint_candidate"
    return {
        "failure_reason": failure_reason,
        "selected_polygon_id": selected[0]["polygon_id"] if selected else None,
        "num_polygon_candidates": len(scored_polygons),
        "num_eligible_outer_footprint_candidates": sum(
            1 for polygon in scored_polygons if polygon.get("eligible_for_outer_footprint")
        ),
        "outer_envelope_area": envelope_report["envelope_area"],
        "outer_envelope_bbox": envelope_report["envelope_bbox"],
        "top_local_loops": [
            {
                key: polygon.get(key)
                for key in (
                    "polygon_id",
                    "area",
                    "bbox",
                    "score",
                    "area_ratio_to_envelope",
                    "bbox_coverage_ratio_to_envelope",
                    "contains_candidate_points_ratio",
                    "roofline_support_ratio",
                    "closure_bridge_length_ratio",
                    "is_local_loop",
                    "rejected_reason",
                )
            }
            for polygon in sorted(
                (p for p in scored_polygons if p.get("is_local_loop")),
                key=lambda p: p.get("score", 0.0),
                reverse=True,
            )[:10]
        ],
    }


def _process_instance(args, instance_id):
    out_dir = args.output_root / instance_id
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path, relaxed_used = _select_npz(instance_id, args.npz_dir, args.existing_npz_dir)

    candidates, source_info = load_roofline_candidates_from_npz(
        npz_path,
        prefer_raw=args.prefer_raw,
        min_score=args.min_score,
        max_lines=args.max_lines,
        coordinate_out="xy",
    )
    source_info["whether_relaxed_inference_used"] = bool(relaxed_used)
    source_info["mask_used_for_generation"] = False
    source_info["mask_used_for_labeling"] = bool(args.use_mask_for_labeling)

    image_shape = None
    if candidates:
        image_shape = (candidates[0]["original_height"], candidates[0]["original_width"])
    mask_path = _read_mask(args.mask_dir, instance_id)
    scored = score_outer_boundary_likelihood(
        candidates,
        image_shape=image_shape,
        mask=mask_path,
        use_mask_for_labeling=args.use_mask_for_labeling,
    )
    closure = close_roofline_graph(
        scored,
        snap_dist=args.snap_dist,
        bridge_gap=args.bridge_gap,
        max_extend_dist=args.max_extend_dist,
    )
    polygons, polygonize_report = polygonize_closed_rooflines(
        closure["closed_lines"],
        min_polygon_area=args.min_polygon_area,
        top_k=args.top_k,
    )
    outer_envelope, envelope_report = estimate_outer_envelope_from_rooflines(
        scored,
        buffer_radius=args.outer_envelope_buffer,
    )
    roofline_edges = [e for e in closure["graph_edges"] if e.get("generated_by") == "roofmapnet"]
    all_candidate_points = _candidate_points(scored)
    scored_polygons = []
    for p in polygons:
        metrics = score_outer_footprint_polygon(
            p["geometry"],
            roofline_edges,
            closure["closure_edges"],
            outer_envelope_polygon=outer_envelope,
            all_candidate_points=all_candidate_points,
            min_area_ratio_to_envelope=args.min_area_ratio_to_envelope,
            min_bbox_coverage_ratio=args.min_bbox_coverage_ratio,
            max_bridge_length_ratio=args.max_bridge_length_ratio,
        )
        item = dict(p)
        item.update(metrics)
        scored_polygons.append(item)
    scored_polygons.sort(key=lambda p: p.get("score", 0.0), reverse=True)
    eligible = [p for p in scored_polygons if p.get("eligible_for_outer_footprint")]
    selected = eligible[:1]
    if selected:
        selected[0]["selected"] = True
    selection_report = _selection_report(scored_polygons, selected, envelope_report, closure["closure_report"])

    polygonize_report["num_polygon_candidates"] = len(scored_polygons)
    polygonize_report["selected_polygon_id"] = selected[0]["polygon_id"] if selected else None
    polygonize_report["failure_reasons"] = _failure_reason(closure["closure_report"], polygonize_report, scored_polygons)
    if selection_report["failure_reason"]:
        polygonize_report["failure_reasons"].append(selection_report["failure_reason"])

    write_feature_collection(out_dir / "roofline_candidates_raw.geojson", candidate_features(candidates, instance_id, "roofmapnet_candidate_raw"))
    write_feature_collection(out_dir / "roofline_candidates_scored.geojson", candidate_features(scored, instance_id))
    write_feature_collection(out_dir / "merged_rooflines.geojson", line_features(closure["merged_lines"], instance_id, "merged_roofline"))
    write_feature_collection(out_dir / "closed_roofline_graph.geojson", graph_features(closure["graph_nodes"], closure["graph_edges"], instance_id))
    write_feature_collection(out_dir / "closure_edges.geojson", line_features(closure["closure_edges"], instance_id, "closure_bridge"))
    write_feature_collection(out_dir / "roofline_only_roofprint_candidates.geojson", polygon_features(scored_polygons, instance_id, "roofline_only_candidate_polygon"))
    write_feature_collection(out_dir / "polygon_candidates_scored.geojson", polygon_features(scored_polygons, instance_id, "polygon_candidate"))
    write_feature_collection(
        out_dir / "outer_envelope.geojson",
        polygon_features([{"polygon_id": "outer_envelope", "geometry": outer_envelope, "area": envelope_report["envelope_area"], "bbox": envelope_report["envelope_bbox"]}], instance_id, "outer_envelope")
        if outer_envelope is not None
        else [],
    )
    write_feature_collection(out_dir / "roofline_only_roofprint.geojson", polygon_features(selected, instance_id, "roofline_only_outer_footprint"))

    overlay = []
    overlay.extend(candidate_features(candidates, instance_id, "roofmapnet_candidate_raw"))
    overlay.extend(candidate_features([c for c in scored if c.get("candidate_role") == "outer_boundary_candidate"], instance_id, "outer_boundary_candidate"))
    overlay.extend(line_features(closure["merged_lines"], instance_id, "merged_roofline"))
    overlay.extend(line_features(closure["closure_edges"], instance_id, "closure_bridge"))
    if outer_envelope is not None:
        overlay.extend(polygon_features([{"polygon_id": "outer_envelope", "geometry": outer_envelope, "area": envelope_report["envelope_area"], "bbox": envelope_report["envelope_bbox"]}], instance_id, "outer_envelope"))
    overlay.extend(polygon_features(scored_polygons, instance_id, "polygon_candidate"))
    overlay.extend(polygon_features(selected, instance_id, "roofline_only_outer_footprint"))
    write_feature_collection(out_dir / "roofline_only_overlay.geojson", overlay)

    _write_json(out_dir / "source_info.json", source_info)
    _write_json(out_dir / "merge_report.json", closure["merge_report"])
    _write_json(out_dir / "closure_report.json", closure["closure_report"])
    _write_json(out_dir / "polygonize_report.json", polygonize_report)
    _write_json(out_dir / "outer_envelope_report.json", envelope_report)
    _write_json(out_dir / "outer_footprint_selection_report.json", selection_report)

    return {
        "instance_id": instance_id,
        "output_dir": str(out_dir),
        "source_info": source_info,
        "input_candidates": len(candidates),
        "outer_boundary_candidates": sum(1 for c in scored if c.get("candidate_role") == "outer_boundary_candidate"),
        "merged_lines": len(closure["merged_lines"]),
        "closure_report": closure["closure_report"],
        "polygonize_report": polygonize_report,
        "outer_envelope_report": envelope_report,
        "selection_report": selection_report,
        "selected_polygon": selected[0] if selected else None,
    }


def main():
    args = parse_args()
    summary = []
    for instance_id in args.instance_ids:
        print(f"Processing {instance_id}...")
        summary.append(_process_instance(args, instance_id))
    compact = []
    for item in summary:
        selected = item["selected_polygon"]
        compact.append(
            {
                "instance_id": item["instance_id"],
                "source_npz_path": item["source_info"]["source_npz_path"],
                "used_line_field": item["source_info"]["used_line_field"],
                "used_score_field": item["source_info"]["used_score_field"],
                "input_candidates": item["input_candidates"],
                "outer_boundary_candidates": item["outer_boundary_candidates"],
                "merged_lines": item["merged_lines"],
                "open_endpoints_before": item["closure_report"]["num_open_endpoints_before"],
                "open_endpoints_after": item["closure_report"]["num_open_endpoints_after"],
                "bridge_edges_added": item["closure_report"]["num_bridge_edges_added"],
                "extension_edges_added": item["closure_report"]["num_extension_edges_added"],
                "bridge_length_ratio": item["closure_report"]["bridge_length_ratio"],
                "polygon_candidates": item["polygonize_report"].get("num_polygon_candidates", 0),
                "outer_envelope_area": item["outer_envelope_report"]["envelope_area"],
                "outer_envelope_bbox": item["outer_envelope_report"]["envelope_bbox"],
                "outer_footprint_failure_reason": item["selection_report"]["failure_reason"],
                "selected_polygon_area": selected.get("area") if selected else None,
                "selected_polygon_bbox": selected.get("bbox") if selected else None,
                "area_ratio_to_envelope": selected.get("area_ratio_to_envelope") if selected else None,
                "bbox_coverage_ratio_to_envelope": selected.get("bbox_coverage_ratio_to_envelope") if selected else None,
                "contains_candidate_points_ratio": selected.get("contains_candidate_points_ratio") if selected else None,
                "roofline_support_ratio": selected.get("roofline_support_ratio") if selected else None,
                "closure_bridge_length_ratio": selected.get("closure_bridge_length_ratio") if selected else None,
                "is_local_loop": selected.get("is_local_loop") if selected else None,
                "failure_reasons": item["polygonize_report"].get("failure_reasons", []),
                "output_dir": item["output_dir"],
            }
        )
    _write_json(args.output_root / "roofline_only_summary.json", compact)
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
