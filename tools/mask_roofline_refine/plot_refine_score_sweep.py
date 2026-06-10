#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LAYERS = {
    "mask": ("mask_roofprint.geojson", "#00bcd4", 2.0),
    "candidates": ("boundary_roofline_candidates.geojson", "#ff9800", 1.2),
    "support": ("support_lines.geojson", "#f44336", 2.2),
    "main_edges": ("main_edges.geojson", "#9c27b0", 1.3),
    "matches": ("support_edge_matches.geojson", "#ffeb3b", 1.8),
    "refined": ("support_refined_roofprint.geojson", "#4caf50", 2.4),
    "old_refined": ("old_edge_refined_roofprint.geojson", "#2196f3", 1.4),
}


def _load_features(path):
    path = Path(path)
    if not path.exists():
        return [], f"missing {path.name}"
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    features = data.get("features", [])
    return features, None if features else f"empty {path.name}"


def _lines_from_geometry(geometry):
    if not geometry:
        return []
    coords = geometry.get("coordinates", [])
    kind = geometry.get("type")
    if kind == "LineString":
        return [coords]
    if kind == "MultiLineString":
        return coords
    if kind == "Polygon":
        return coords
    if kind == "MultiPolygon":
        return [ring for polygon in coords for ring in polygon]
    return []


def _draw_layer(ax, instance_dir, layer_name, warnings, annotate=False):
    filename, color, linewidth = LAYERS[layer_name]
    features, warning = _load_features(Path(instance_dir) / filename)
    if warning:
        warnings.append(warning)
    for feature in features:
        lines = _lines_from_geometry(feature.get("geometry"))
        for points in lines:
            if len(points) < 2:
                continue
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            ax.plot(xs, ys, color=color, linewidth=linewidth, alpha=0.9, label=layer_name)
        if annotate and lines and lines[0]:
            props = feature.get("properties", {})
            label = props.get("support_line_id")
            score = props.get("outer_boundary_score")
            if label and score is not None:
                x, y = lines[0][0]
                ax.text(x, y, f"{label}\n{score:.2f}", color=color, fontsize=5)


def _plot(dom_image, instance_dir, output_path, title, layer_names, annotate_support=False):
    image = plt.imread(dom_image)
    height, width = image.shape[:2]
    fig, ax = plt.subplots(figsize=(10, 10), dpi=160)
    ax.imshow(image, origin="upper")
    warnings = []
    for layer_name in layer_names:
        _draw_layer(ax, instance_dir, layer_name, warnings, annotate=annotate_support and layer_name == "support")
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("DOM pixel x")
    ax.set_ylabel("DOM pixel y")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        ax.legend(unique.values(), unique.keys(), loc="upper right", fontsize=7)
    if warnings:
        ax.text(
            0.01,
            0.01,
            "warning: " + "; ".join(sorted(set(warnings))),
            transform=ax.transAxes,
            color="red",
            fontsize=7,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "red"},
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"PNG was not generated: {output_path}")
    return str(output_path)


def plot_instance(instance_dir, dom_image, instance_id, score):
    instance_dir = Path(instance_dir)
    output_dir = instance_dir / "visualization"
    prefix = f"{instance_id} min_roofline_score={float(score):.2f}"
    return {
        "png_roofline_candidates": _plot(
            dom_image, instance_dir, output_dir / "roofline_candidates.png",
            f"{prefix} boundary roofline candidates", ["candidates"],
        ),
        "png_support_lines": _plot(
            dom_image, instance_dir, output_dir / "support_lines.png",
            f"{prefix} support lines", ["support"], annotate_support=True,
        ),
        "png_refined_overlay": _plot(
            dom_image, instance_dir, output_dir / "refined_overlay.png",
            f"{prefix} refined overlay", ["mask", "old_refined", "support", "refined"],
        ),
        "png_all_overlay": _plot(
            dom_image, instance_dir, output_dir / "all_overlay.png",
            f"{prefix} all overlay", ["mask", "candidates", "support", "main_edges", "matches", "refined"],
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Plot V2 mask roofline refinement score-sweep PNGs.")
    parser.add_argument("--instance-dir", type=Path, required=True)
    parser.add_argument("--dom-image", type=Path, required=True)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--score", type=float, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    print(json.dumps(plot_instance(args.instance_dir, args.dom_image, args.instance_id, args.score), indent=2))


if __name__ == "__main__":
    main()
