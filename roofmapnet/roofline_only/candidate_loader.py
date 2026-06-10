from pathlib import Path
from typing import Optional

import numpy as np

from roofmapnet.roofline_only.line_geometry import line_angle_deg, line_length


def _scalar(npz, key, default=None):
    if key not in npz.files:
        return default
    value = npz[key]
    try:
        return value.item()
    except Exception:
        return value


def _choose_fields(npz, prefer_raw: bool):
    if prefer_raw and "lines_raw" in npz.files and "score_raw" in npz.files:
        return "lines_raw", "score_raw"
    if not prefer_raw and "lines_before_geometry" in npz.files and "adjusted_score" in npz.files:
        return "lines_before_geometry", "adjusted_score"
    if "lines" in npz.files and "score" in npz.files:
        return "lines", "score"
    if "lines_before_geometry" in npz.files and "adjusted_score" in npz.files:
        return "lines_before_geometry", "adjusted_score"
    if "lines_raw" in npz.files and "score_raw" in npz.files:
        return "lines_raw", "score_raw"
    raise KeyError("No supported roofline fields found in NPZ")


def _to_xy_dom_pixels(lines_yx, original_width: float, original_height: float, coordinate_out: str):
    if coordinate_out not in {"xy", "xy_128"}:
        raise ValueError("coordinate_out must be 'xy' or 'xy_128'")
    lines_yx = np.asarray(lines_yx, dtype=float)
    xy = lines_yx[:, :, ::-1].copy()
    if coordinate_out == "xy":
        xy[:, :, 0] *= float(original_width) / 128.0
        xy[:, :, 1] *= float(original_height) / 128.0
    return xy


def load_roofline_candidates_from_npz(
    npz_path,
    prefer_raw: bool = True,
    min_score: float = 0.05,
    max_lines: Optional[int] = None,
    coordinate_out: str = "xy",
):
    npz_path = Path(npz_path)
    data = np.load(npz_path, allow_pickle=True)
    used_line_field, used_score_field = _choose_fields(data, prefer_raw=prefer_raw)
    lines = np.asarray(data[used_line_field], dtype=float)
    scores = np.asarray(data[used_score_field], dtype=float)

    original_width = float(_scalar(data, "original_width", 128.0))
    original_height = float(_scalar(data, "original_height", 128.0))
    image_name = str(_scalar(data, "image_name", npz_path.with_suffix(".png").name))
    image_path = str(_scalar(data, "image_path", ""))

    n_before = int(len(lines))
    keep = scores >= float(min_score)
    lines = lines[keep]
    scores = scores[keep]
    n_after_score = int(len(lines))

    if max_lines is not None and len(lines) > max_lines:
        order = np.argsort(scores)[::-1][: int(max_lines)]
        lines = lines[order]
        scores = scores[order]
    else:
        order = np.arange(len(lines))

    xy_lines = _to_xy_dom_pixels(lines, original_width, original_height, coordinate_out)
    candidates = []
    for i, (line, score) in enumerate(zip(xy_lines, scores)):
        points = [[float(line[0, 0]), float(line[0, 1])], [float(line[1, 0]), float(line[1, 1])]]
        candidates.append(
            {
                "line_id": f"{npz_path.stem}_{i:04d}",
                "points": points,
                "score": float(score),
                "length": line_length(points),
                "angle_deg": line_angle_deg(points),
                "source_npz": str(npz_path),
                "used_line_field": used_line_field,
                "used_score_field": used_score_field,
                "coordinate_type": "dom_pixel" if coordinate_out == "xy" else "model_128_xy",
                "image_name": image_name,
                "image_path": image_path,
                "original_width": original_width,
                "original_height": original_height,
                "source_rank": int(order[i]) if i < len(order) else i,
            }
        )

    source_info = {
        "source_npz_path": str(npz_path),
        "used_line_field": used_line_field,
        "used_score_field": used_score_field,
        "prefer_raw": bool(prefer_raw),
        "min_score": float(min_score),
        "max_lines": None if max_lines is None else int(max_lines),
        "num_lines_before_score_filter": n_before,
        "num_lines_after_score_filter": n_after_score,
        "num_lines_after_max_lines": len(candidates),
        "coordinate_out": coordinate_out,
        "coordinate_type": "dom_pixel" if coordinate_out == "xy" else "model_128_xy",
        "original_width": original_width,
        "original_height": original_height,
    }
    return candidates, source_info

