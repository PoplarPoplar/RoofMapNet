from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .geometry_utils import bbox, close_ring, edges


def _plot_polygon(ax, pts, color, label, linewidth=2.0):
    ring = close_ring(pts)
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    ax.plot(xs, ys, color=color, linewidth=linewidth, label=label)


def _plot_lines(ax, lines, color, linewidth=1.0, alpha=0.7, label=None):
    first = True
    for line in lines:
        pts = line["points"] if isinstance(line, dict) else line
        ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], color=color, linewidth=linewidth, alpha=alpha, label=label if first else None)
        first = False


def write_diagnostics(out_dir, dom_image, base_polygon_px, refined_polygon_px, rooflines, supports, config):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_overlay(out_dir / "diagnostic_overlay.png", dom_image, base_polygon_px, refined_polygon_px, rooflines, supports, config)
    _plot_rooflines(out_dir / "rooflines_all.png", dom_image, rooflines, config)
    _plot_supports(out_dir / "support_lines.png", dom_image, base_polygon_px, refined_polygon_px, supports, config)
    _plot_compare(out_dir / "polygon_compare.png", dom_image, base_polygon_px, refined_polygon_px, config)


def _base_ax(path, dom_image, config):
    fig, ax = plt.subplots(figsize=(8, 8), dpi=config.plot_dpi)
    ax.imshow(dom_image)
    ax.set_axis_off()
    ax.set_xlim(0, dom_image.size[0])
    ax.set_ylim(dom_image.size[1], 0)
    return fig, ax


def _save(fig, path):
    fig.tight_layout(pad=0)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _plot_overlay(path, dom_image, base, refined, rooflines, supports, config):
    fig, ax = _base_ax(path, dom_image, config)
    _plot_lines(ax, rooflines, "#888888", linewidth=0.7, alpha=0.35, label="all rooflines")
    _plot_lines(ax, [s["support_line"] for s in supports if s["source"] == "roofline"], "#00b050", linewidth=2.0, alpha=0.9, label="roofline support")
    _plot_lines(ax, [s["support_line"] for s in supports if s["source"].startswith("synthetic")], "#ff9900", linewidth=1.5, alpha=0.85, label="synthetic")
    _plot_lines(ax, [s["support_line"] for s in supports if s["source"] == "regularized"], "#cc0000", linewidth=1.5, alpha=0.85, label="regularized")
    _plot_polygon(ax, base, "#0066ff", "base", 2.0)
    _plot_polygon(ax, refined, "#ff00ff", "refined", 2.2)
    ax.legend(loc="upper right", fontsize=7)
    _save(fig, path)


def _plot_rooflines(path, dom_image, rooflines, config):
    fig, ax = _base_ax(path, dom_image, config)
    _plot_lines(ax, rooflines, "#00ffff", linewidth=1.0, alpha=0.8, label="rooflines")
    _save(fig, path)


def _plot_supports(path, dom_image, base, refined, supports, config):
    fig, ax = _base_ax(path, dom_image, config)
    for item in supports:
        color = {"roofline": "#00b050", "regularized": "#cc0000"}.get(item["source"], "#ff9900")
        _plot_lines(ax, [item["support_line"]], color, linewidth=2.0, alpha=0.9)
    _plot_polygon(ax, base, "#0066ff", "base", 1.5)
    _plot_polygon(ax, refined, "#ff00ff", "refined", 2.0)
    _save(fig, path)


def _plot_compare(path, dom_image, base, refined, config):
    fig, ax = _base_ax(path, dom_image, config)
    _plot_polygon(ax, base, "#0066ff", "base", 2.0)
    _plot_polygon(ax, refined, "#ff00ff", "refined", 2.2)
    ax.legend(loc="upper right", fontsize=7)
    _save(fig, path)
