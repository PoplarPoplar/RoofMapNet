#!/usr/bin/env python3
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.mask_roofline_refine.plot_refine_score_sweep import plot_instance
from tools.mask_roofline_refine.run_mask_roofline_refine import INSTANCES_ROOT, write_json
from tools.mask_roofline_refine.run_mask_roofline_refine_v2 import BATCH_NPZ_DIR

OUTPUT_ROOT = Path("/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/score_sweep")
DEFAULT_INSTANCES = ["instance_001", "instance_004", "instance_009"]
DEFAULT_SCORES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
CSV_FIELDS = [
    "score", "instance_id", "mask_valid", "input_roofline_count", "boundary_candidate_count",
    "support_line_count", "main_edge_count", "matched_main_edge_count", "matched_main_edge_ratio",
    "support_line_alignment_score", "roofline_support_ratio", "area_change_ratio", "valid",
    "warning_count", "warnings", "output_dir", "png_roofline_candidates", "png_support_lines",
    "png_refined_overlay", "png_all_overlay",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Sweep V2 roofline score thresholds without rerunning RoofMapNet.")
    parser.add_argument("--instance-ids", nargs="+", default=DEFAULT_INSTANCES)
    parser.add_argument("--instance-json", type=Path)
    parser.add_argument("--scores", nargs="+", type=float, default=DEFAULT_SCORES)
    parser.add_argument("--instances-root", type=Path, default=INSTANCES_ROOT)
    parser.add_argument("--npz-dir", type=Path, default=BATCH_NPZ_DIR)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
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
    parser.add_argument("--make-png", action="store_true")
    return parser.parse_args()


def _instance_ids(args):
    if args.instance_json is None:
        return args.instance_ids
    with open(args.instance_json, encoding="utf-8") as handle:
        data = json.load(handle)
    return data["selected_instances"] if isinstance(data, dict) else data


def _run_v2(args, score, score_output):
    script = REPO_ROOT / "tools/mask_roofline_refine/run_mask_roofline_refine_v2.py"
    command = [
        sys.executable, str(script),
        "--instances-root", str(args.instances_root),
        "--npz-dir", str(args.npz_dir),
        "--output-root", str(score_output),
        "--min-roofline-score", str(score),
        "--max-lines", str(args.max_lines),
        "--max-boundary-dist", str(args.max_boundary_dist),
        "--support-angle-bin-size", str(args.support_angle_bin_size),
        "--support-max-line-dist", str(args.support_max_line_dist),
        "--min-support-count", str(args.min_support_count),
        "--min-total-support-length", str(args.min_total_support_length),
        "--support-max-mean-boundary-dist", str(args.support_max_mean_boundary_dist),
        "--min-outer-boundary-score", str(args.min_outer_boundary_score),
        "--simplify-tolerance", str(args.simplify_tolerance),
        "--min-main-edge-length", str(args.min_main_edge_length),
        "--max-snap-dist", str(args.max_snap_dist),
        "--max-angle-diff", str(args.max_angle_diff),
        "--max-vertex-shift", str(args.max_vertex_shift),
    ]
    if args.instance_json is not None:
        command.extend(["--instance-json", str(args.instance_json)])
    else:
        command.extend(["--instance-ids", *_instance_ids(args)])
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def _read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _summary_row(args, score, instance_id, score_output):
    instance_dir = score_output / instance_id
    report = _read_json(instance_dir / "compare_refinement_report.json")
    row = {
        "score": float(score),
        "instance_id": instance_id,
        "mask_valid": bool(report.get("mask_valid", False)),
        "input_roofline_count": int(report.get("input_roofline_count_after_score_filter", 0)),
        "boundary_candidate_count": int(report.get("boundary_roofline_candidate_count", 0)),
        "support_line_count": int(report.get("support_line_count", 0)),
        "main_edge_count": int(report.get("main_edge_count", 0)),
        "matched_main_edge_count": int(report.get("matched_main_edge_count", 0)),
        "matched_main_edge_ratio": float(report.get("matched_main_edge_ratio", 0.0)),
        "support_line_alignment_score": float(report.get("support_line_alignment_score", 0.0)),
        "roofline_support_ratio": float(report.get("roofline_support_ratio", 0.0)),
        "area_change_ratio": float(report.get("area_change_ratio", 0.0)),
        "valid": bool(report.get("valid", False)),
        "warning_count": int(report.get("warning_count", len(report.get("warnings", [])))),
        "warnings": report.get("warnings", []),
        "output_dir": str(instance_dir),
        "png_roofline_candidates": "",
        "png_support_lines": "",
        "png_refined_overlay": "",
        "png_all_overlay": "",
    }
    if args.make_png:
        dom_image = args.instances_root / instance_id / "01_footprint_dom_sam/dom/result_0.png"
        row.update(plot_instance(instance_dir, dom_image, instance_id, score))
    return row


def _quality(row):
    if not row["mask_valid"] or not row["valid"]:
        return -1e9
    sufficiency_penalty = 0.0
    if row["boundary_candidate_count"] < 10:
        sufficiency_penalty += 0.25
    if row["support_line_count"] < 2:
        sufficiency_penalty += 0.35
    area_penalty = max(0.0, row["area_change_ratio"] - 0.15)
    return (
        0.35 * row["matched_main_edge_ratio"]
        + 0.30 * row["support_line_alignment_score"]
        + 0.20 * row["roofline_support_ratio"]
        - 0.30 * area_penalty
        - 0.04 * row["warning_count"]
        - sufficiency_penalty
    )


def _recommend(rows):
    focus_scores = {0.15, 0.20, 0.25}
    instances = sorted({row["instance_id"] for row in rows})
    by_instance = {}
    for instance_id in instances:
        candidates = [row for row in rows if row["instance_id"] == instance_id and round(row["score"], 2) in focus_scores]
        viable = [row for row in candidates if _quality(row) > -1e8]
        by_instance[instance_id] = max(viable, key=_quality)["score"] if viable else None
    score_quality = {}
    for score in sorted(focus_scores):
        candidates = [row for row in rows if round(row["score"], 2) == score and _quality(row) > -1e8]
        if candidates:
            score_quality[score] = sum(_quality(row) for row in candidates) / len(candidates)
    global_score = max(score_quality, key=score_quality.get) if score_quality else None
    return global_score, by_instance


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["warnings"] = " | ".join(row["warnings"])
            writer.writerow(csv_row)


def main():
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for score in args.scores:
        score_output = args.output_root / f"score_{score:.2f}"
        print(f"Running V2 refinement for min_roofline_score={score:.2f}...")
        _run_v2(args, score, score_output)
        rows.extend(_summary_row(args, score, instance_id, score_output) for instance_id in _instance_ids(args))
    recommended_score, recommended_by_instance = _recommend(rows)
    summary = {
        "generation_method": "mask_guided_support_line_refinement_score_sweep",
        "roofmapnet_inference_rerun": False,
        "npz_dir": str(args.npz_dir),
        "scores": [float(score) for score in args.scores],
        "recommended_score": recommended_score,
        "recommended_scores_by_instance": recommended_by_instance,
        "rows": rows,
    }
    write_json(args.output_root / "score_sweep_summary.json", summary)
    _write_csv(args.output_root / "score_sweep_summary.csv", rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
