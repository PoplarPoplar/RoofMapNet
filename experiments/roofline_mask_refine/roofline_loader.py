from pathlib import Path
from typing import Optional

import numpy as np

from .config import DEFAULT_NPZ_DIRS
from .geometry_utils import angle_deg, angle_diff_deg, length, normal_distance, projection_metrics


def select_roofline_npz(instance_id: str, roofline_npz: Optional[Path] = None, npz_dir: Optional[Path] = None) -> Optional[Path]:
    if roofline_npz is not None:
        path = Path(roofline_npz)
        return path if path.exists() else None
    dirs = []
    if npz_dir is not None:
        dirs.append(Path(npz_dir))
    dirs.extend(DEFAULT_NPZ_DIRS)
    for directory in dirs:
        path = directory / f"{instance_id}.npz"
        if path.exists():
            return path
    return None


def _choose_fields(npz):
    if "lines_raw" in npz.files and "score_raw" in npz.files:
        return "lines_raw", "score_raw"
    if "lines" in npz.files and "score" in npz.files:
        return "lines", "score"
    if "lines_before_geometry" in npz.files and "adjusted_score" in npz.files:
        return "lines_before_geometry", "adjusted_score"
    raise KeyError(f"No supported line/score fields in NPZ. keys={npz.files}")


def _scalar(npz, key, default):
    if key not in npz.files:
        return default
    value = npz[key]
    try:
        return value.item()
    except Exception:
        return value


def load_rooflines(instance_id, roofline_npz=None, npz_dir=None, min_score=0.05, max_lines=500, config=None):
    npz_path = select_roofline_npz(instance_id, roofline_npz=roofline_npz, npz_dir=npz_dir)
    if npz_path is None:
        raise FileNotFoundError(
            f"RoofMapNet NPZ not found for {instance_id}. Use --roofline-npz or --npz-dir to specify lines_raw/score_raw output."
        )
    data = np.load(npz_path, allow_pickle=True)
    line_field, score_field = _choose_fields(data)
    raw_lines = np.asarray(data[line_field], dtype=float)
    scores = np.asarray(data[score_field], dtype=float).reshape(-1)
    original_width = float(_scalar(data, "original_width", 128.0))
    original_height = float(_scalar(data, "original_height", 128.0))

    keep = scores >= float(min_score)
    raw_lines = raw_lines[keep]
    scores = scores[keep]
    if max_lines and len(raw_lines) > max_lines:
        order = np.argsort(scores)[::-1][: int(max_lines)]
        raw_lines = raw_lines[order]
        scores = scores[order]
    else:
        order = np.arange(len(raw_lines))

    # RoofMapNet 保存的是 [y, x]，这里统一转成 DOM 像素 [x, y]。
    xy = raw_lines[:, :, ::-1].copy()
    xy[:, :, 0] *= original_width / 128.0
    xy[:, :, 1] *= original_height / 128.0

    lines = []
    for i, (line, score) in enumerate(zip(xy, scores)):
        pts = [(float(line[0, 0]), float(line[0, 1])), (float(line[1, 0]), float(line[1, 1]))]
        if length(pts) <= 1e-6:
            continue
        lines.append(
            {
                "roofline_index": int(i),
                "source_rank": int(order[i]) if i < len(order) else int(i),
                "points": pts,
                "score": float(score),
                "length": length(pts),
                "angle_deg": angle_deg(pts),
                "source_npz": str(npz_path),
                "used_line_field": line_field,
                "used_score_field": score_field,
            }
        )
    deduped = light_dedup(lines, config)
    info = {
        "source_npz_path": str(npz_path),
        "used_line_field": line_field,
        "used_score_field": score_field,
        "num_lines_before_score_filter": int(len(scores) + int((~keep).sum())),
        "num_lines_after_score_filter": int(len(raw_lines)),
        "num_lines_after_dedup": int(len(deduped)),
        "min_score": float(min_score),
        "coordinate_type": "dom_pixel_xy",
    }
    return deduped, info


def light_dedup(lines, config=None):
    if config is None:
        return lines
    kept = []
    for line in sorted(lines, key=lambda x: x["score"], reverse=True):
        duplicate = False
        for prev in kept:
            if angle_diff_deg(line["angle_deg"], prev["angle_deg"]) > config.dedup_angle_deg:
                continue
            if normal_distance(prev["points"], line["points"]) > config.dedup_distance_px:
                continue
            overlap, _ = projection_metrics(prev["points"], line["points"])
            rev_overlap, _ = projection_metrics(line["points"], prev["points"])
            if max(overlap, rev_overlap) >= config.dedup_overlap_ratio:
                duplicate = True
                break
        if not duplicate:
            kept.append(line)
    return kept
