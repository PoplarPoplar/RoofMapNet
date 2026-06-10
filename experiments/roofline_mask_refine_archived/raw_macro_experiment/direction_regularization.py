import math
from dataclasses import dataclass

from .geometry_utils import angle_deg, angle_diff_deg, length


@dataclass(frozen=True)
class DirectionRegularizationConfig:
    angle_tol_deg: float = 10.0


def regularize_support_line_directions(supports, dominant_angle_deg, config=None):
    """Snap support-line directions to dominant/orthogonal families when already close."""
    if dominant_angle_deg is None:
        return [dict(item) for item in supports], {
            "direction_regularization_mode": "dominant_orthogonal",
            "dominant_angle_deg": None,
            "num_direction_snapped_edges": 0,
            "direction_snap_records": [],
            "warning": "dominant_angle_missing",
        }
    cfg = _coerce_config(config)
    targets = [float(dominant_angle_deg) % 180.0, (float(dominant_angle_deg) + 90.0) % 180.0]
    snapped = []
    records = []
    for item in supports:
        row = dict(item)
        line = row.get("support_line")
        if not line:
            snapped.append(row)
            continue
        before = angle_deg(line)
        target = min(targets, key=lambda a: angle_diff_deg(before, a))
        diff = angle_diff_deg(before, target)
        if diff <= cfg.angle_tol_deg:
            new_line = _line_through_midpoint(line, target)
            after = angle_deg(new_line)
            row["support_line_before_direction_regularization"] = line
            row["support_line"] = new_line
            row["direction_snapped"] = True
            row["direction_snap_target_deg"] = float(target)
            row["angle_before_deg"] = float(before)
            row["angle_after_deg"] = float(after)
            row["direction_snap_angle_diff_deg"] = float(diff)
            records.append(
                {
                    "edge_index": row.get("edge_index"),
                    "source": row.get("source"),
                    "angle_before_deg": float(before),
                    "angle_after_deg": float(after),
                    "target_angle_deg": float(target),
                    "angle_diff_deg": float(diff),
                }
            )
        else:
            row["direction_snapped"] = False
            row["angle_before_deg"] = float(before)
            row["direction_snap_reject_reason"] = "angle_not_close_to_dominant_family"
        snapped.append(row)
    return snapped, {
        "direction_regularization_mode": "dominant_orthogonal",
        "dominant_angle_deg": float(dominant_angle_deg),
        "num_direction_snapped_edges": len(records),
        "direction_snap_records": records,
        "ortho_snap_angle_tol_deg": float(cfg.angle_tol_deg),
    }


def _coerce_config(config) -> DirectionRegularizationConfig:
    if isinstance(config, DirectionRegularizationConfig):
        return config
    if config is None:
        return DirectionRegularizationConfig()
    return DirectionRegularizationConfig(
        angle_tol_deg=float(getattr(config, "ortho_snap_angle_tol_deg", getattr(config, "direction_snap_angle_tol_deg", 10.0)))
    )


def _line_through_midpoint(line, angle):
    p, q = line
    mx = (float(p[0]) + float(q[0])) * 0.5
    my = (float(p[1]) + float(q[1])) * 0.5
    half_len = max(length(line), 1e-9) * 0.5
    rad = math.radians(float(angle))
    dx = math.cos(rad) * half_len
    dy = math.sin(rad) * half_len
    # 保持与原线方向一致，避免后续诊断图出现反向跳变。
    candidate = [(mx - dx, my - dy), (mx + dx, my + dy)]
    before = angle_deg(line)
    if angle_diff_deg(before, angle_deg(candidate)) > angle_diff_deg(before, angle_deg([candidate[1], candidate[0]])):
        candidate = [candidate[1], candidate[0]]
    return candidate
