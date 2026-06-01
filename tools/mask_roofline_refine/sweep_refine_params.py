#!/usr/bin/env python3
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

CONFIGS = [
    (0.15, 15, 15, 20), (0.20, 15, 15, 20), (0.30, 15, 15, 20),
    (0.20, 10, 15, 20), (0.20, 20, 15, 20), (0.20, 15, 10, 20),
    (0.20, 15, 20, 20), (0.20, 15, 15, 15), (0.20, 15, 15, 30),
    (0.30, 10, 10, 15),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run a compact mask-roofline refinement sweep.")
    parser.add_argument("--instance-json", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine/sweeps"))
    return parser.parse_args()


def mean(items, key):
    values = [float(item[key]) for item in items if item.get("mask_valid") and item.get(key) is not None]
    return sum(values) / len(values) if values else 0.0


def main():
    args = parse_args()
    rows = []
    runner = Path(__file__).with_name("run_mask_roofline_refine.py")
    for index, (score, boundary_dist, snap_dist, angle_diff) in enumerate(CONFIGS):
        name = f"sweep_{index:02d}"
        output_dir = args.output_root / name / "results"
        command = [
            sys.executable, str(runner), "--instance-json", str(args.instance_json), "--output-root", str(output_dir),
            "--min-roofline-score", str(score), "--max-boundary-dist", str(boundary_dist),
            "--max-snap-dist", str(snap_dist), "--max-angle-diff", str(angle_diff),
        ]
        subprocess.run(command, check=True)
        summary = json.load(open(output_dir / "mask_roofline_refine_summary.json", encoding="utf-8"))
        valid = [item for item in summary if item.get("mask_valid")]
        row = {
            "sweep": name, "min_roofline_score": score, "max_boundary_dist": boundary_dist,
            "max_snap_dist": snap_dist, "max_angle_diff": angle_diff,
            "processed_instances": len(summary), "success_count": len(valid),
            "mean_refined_edge_ratio": mean(valid, "refined_edge_ratio"),
            "mean_roofline_support_ratio": mean(valid, "roofline_support_ratio"),
            "mean_area_change_ratio": mean(valid, "area_change_ratio"),
            "warning_count": sum(len(item.get("warnings", [])) for item in summary),
        }
        rows.append(row)
    args.output_root.mkdir(parents=True, exist_ok=True)
    with open(args.output_root / "sweep_summary.json", "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
    with open(args.output_root / "sweep_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
