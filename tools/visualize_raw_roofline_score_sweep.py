#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roofmapnet.mask_roofline_refine.geojson_io import roofline_features, write_features
from roofmapnet.roofline_only.candidate_loader import load_roofline_candidates_from_npz

INSTANCES_ROOT = Path(
    "/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/"
    "gongan_instance_parts_dom_sam_proxy_v1/instances"
)
OUTPUT_ROOT = Path("/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_all")
DEFAULT_SCORES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize raw RoofMapNet rooflines at multiple score thresholds.")
    parser.add_argument("--npz-dir", type=Path, required=True)
    parser.add_argument("--instances-root", type=Path, default=INSTANCES_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--scores", nargs="+", type=float, default=DEFAULT_SCORES)
    parser.add_argument("--max-lines", type=int)
    parser.add_argument("--debug-line-ids", action="store_true")
    return parser.parse_args()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def _plot(image_path, rooflines, output_path, title, debug_line_ids=False):
    image = plt.imread(image_path)
    height, width = image.shape[:2]
    fig, ax = plt.subplots(figsize=(12, 12), dpi=160)
    ax.imshow(image, origin="upper")
    for index, line in enumerate(rooflines):
        points = line["points"]
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        ax.plot(xs, ys, color="red", linewidth=1.2, alpha=0.75)
        if debug_line_ids:
            mid_x = (xs[0] + xs[1]) / 2.0
            mid_y = (ys[0] + ys[1]) / 2.0
            ax.text(
                mid_x,
                mid_y,
                f"{index}:{line['score']:.2f}",
                color="yellow",
                fontsize=5,
                bbox={"facecolor": "black", "alpha": 0.45, "edgecolor": "none", "pad": 0.2},
            )
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.axis("off")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"PNG was not generated: {output_path}")


def _write_csv(path, rows):
    fields = [
        "score", "instance_id", "raw_roofline_count", "filtered_roofline_count",
        "used_line_field", "used_score_field", "source_npz", "dom_image", "geojson", "png", "debug_png",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    npz_paths = sorted(args.npz_dir.glob("*.npz"))
    if not npz_paths:
        raise FileNotFoundError(f"No NPZ files found in {args.npz_dir}")
    rows = []
    for score in args.scores:
        score_root = args.output_root / f"score_{score:.2f}" / "roofmapnet_outputs"
        for npz_path in npz_paths:
            instance_id = npz_path.stem
            dom_image = args.instances_root / instance_id / "01_footprint_dom_sam" / "dom" / "result_0.png"
            if not dom_image.exists():
                print(f"Skipping {instance_id}: DOM image missing")
                continue
            rooflines, source_info = load_roofline_candidates_from_npz(
                npz_path,
                prefer_raw=True,
                min_score=score,
                max_lines=args.max_lines,
                coordinate_out="xy",
            )
            geojson_path = score_root / "geojson" / f"{instance_id}.geojson"
            png_path = score_root / "vis" / f"{instance_id}.png"
            debug_png_path = score_root / "vis" / f"{instance_id}_debug_ids.png"
            write_features(geojson_path, roofline_features(rooflines, instance_id))
            title = f"{instance_id} raw rooflines score >= {score:.2f} (n={len(rooflines)})"
            _plot(dom_image, rooflines, png_path, title)
            if args.debug_line_ids:
                _plot(dom_image, rooflines, debug_png_path, title, debug_line_ids=True)
            row = {
                "score": float(score),
                "instance_id": instance_id,
                "raw_roofline_count": source_info["num_lines_before_score_filter"],
                "filtered_roofline_count": len(rooflines),
                "used_line_field": source_info["used_line_field"],
                "used_score_field": source_info["used_score_field"],
                "source_npz": str(npz_path),
                "dom_image": str(dom_image),
                "geojson": str(geojson_path),
                "png": str(png_path),
                "debug_png": str(debug_png_path) if args.debug_line_ids else "",
            }
            rows.append(row)
            print(f"{score:.2f} {instance_id}: {len(rooflines)} raw rooflines")
    summary = {
        "generation_method": "raw_roofline_score_filter_from_existing_npz",
        "roofmapnet_inference_rerun_per_score": False,
        "npz_dir": str(args.npz_dir),
        "scores": [float(score) for score in args.scores],
        "max_lines": args.max_lines,
        "coordinate_type": "dom_pixel",
        "coordinate_order": "xy",
        "rows": rows,
    }
    write_json(args.output_root / "raw_roofline_score_sweep_summary.json", summary)
    _write_csv(args.output_root / "raw_roofline_score_sweep_summary.csv", rows)


if __name__ == "__main__":
    main()
