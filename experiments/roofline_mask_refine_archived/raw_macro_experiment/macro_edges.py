import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from .geometry_utils import (
    angle_deg,
    angle_diff_deg,
    edges,
    ensure_ccw,
    length,
    open_ring,
    point_distance,
    polygon_area,
    polygon_iou,
    signed_distance_to_line,
    unit_direction,
)


@dataclass(frozen=True)
class MacroEdgeConfig:
    simplify_tolerance_px: float = 14.0
    min_edge_length_px: float = 10.0
    collinear_merge_angle_deg: float = 12.0
    fit_max_rms_px: float = 8.0
    fit_min_points: int = 3
    dominant_angle_tolerance_deg: float = 10.0
    dominant_snap_strength: float = 0.35
    max_merge_passes: int = 8


def extract_macro_edges_from_raw_polygon(raw_polygon_pixel, rooflines_pixel=None, dominant_angle_deg=None, config=None):
    """从 raw mask polygon 提取逻辑大边；不做 legacy ortho_snap。"""
    cfg = _coerce_config(config)
    raw = _remove_duplicate_points(open_ring(raw_polygon_pixel))
    raw = _remove_short_edges(raw, cfg.min_edge_length_px * 0.35)
    dominant = dominant_angle_deg if dominant_angle_deg is not None else estimate_dominant_angle(raw)
    simplified = _douglas_peucker_closed(raw, cfg.simplify_tolerance_px)
    simplified = _remove_short_edges(simplified, cfg.min_edge_length_px)
    macro = _merge_near_collinear(simplified, cfg)
    macro = ensure_ccw(macro)

    raw_segments = _assign_raw_points_to_macro_edges(raw, macro)
    macro_edges = []
    for idx, edge in enumerate(edges(macro)):
        segment_points = raw_segments[idx] if idx < len(raw_segments) else [edge[0], edge[1]]
        fit = fit_line_to_points(segment_points, fallback_line=edge, cfg=cfg, dominant_angle_deg=dominant)
        macro_edges.append(
            {
                "edge_index": int(idx),
                "edge": edge,
                "raw_point_count": int(len(segment_points)),
                "raw_contour_points": segment_points,
                "mask_fit_line": fit["line"],
                "mask_fit_rms_px": fit["rms_px"],
                "mask_fit_reliable": fit["reliable"],
                "dominant_soft_prior_used": fit["dominant_soft_prior_used"],
                "dominant_soft_prior_target_deg": fit["dominant_soft_prior_target_deg"],
                "macro_edge_angle_deg": float(angle_deg(edge)),
                "mask_fit_angle_deg": float(angle_deg(fit["line"])),
            }
        )

    area_raw = polygon_area(raw)
    area_macro = polygon_area(macro)
    report = {
        "raw_num_vertices": int(len(raw)),
        "macro_num_edges": int(len(macro_edges)),
        "macro_simplify_tolerance_px": float(cfg.simplify_tolerance_px),
        "macro_area_raw": float(area_raw),
        "macro_area": float(area_macro),
        "macro_area_change_ratio": float(abs(area_macro - area_raw) / max(area_raw, 1e-9)),
        "macro_raw_iou": float(polygon_iou(raw, macro)),
        "dominant_direction_used": dominant is not None,
        "dominant_angle_deg": None if dominant is None else float(dominant),
        "dominant_direction_mode": "soft_prior_not_ortho_snap",
        "config": asdict(cfg),
    }
    return {"raw_polygon": raw, "macro_polygon": macro, "macro_edges": macro_edges, "report": report}


def build_macro_supports(edge_matches, macro_edges):
    """把 roofline match 与 macro mask-fit fallback 合成 support line。"""
    supports = []
    for match, macro in zip(edge_matches, macro_edges):
        item = dict(match)
        item["macro_edge_index"] = int(macro["edge_index"])
        item["macro_edge"] = macro["edge"]
        item["macro_raw_point_count"] = int(macro["raw_point_count"])
        item["mask_fit_line"] = macro["mask_fit_line"]
        item["mask_fit_rms_px"] = macro["mask_fit_rms_px"]
        item["mask_fit_reliable"] = macro["mask_fit_reliable"]
        item["dominant_soft_prior_used"] = macro["dominant_soft_prior_used"]
        item["dominant_soft_prior_target_deg"] = macro["dominant_soft_prior_target_deg"]
        if match.get("source") == "roofline":
            item["source"] = "roofline"
        elif macro.get("mask_fit_reliable"):
            item["source"] = "macro_mask_fit"
            item["support_line"] = macro["mask_fit_line"]
            item["matched_roofline_index"] = None
            item["reject_reason"] = match.get("reject_reason")
        else:
            item["source"] = "macro_synthetic"
            item["support_line"] = macro["edge"]
            item["matched_roofline_index"] = None
            item["reject_reason"] = match.get("reject_reason") or "mask_fit_unreliable"
        supports.append(item)
    return supports


def estimate_dominant_angle(points) -> float | None:
    """按长边加权估计主方向，只作为 soft prior。"""
    es = [(e, length(e)) for e in edges(points)]
    es = [(e, l) for e, l in es if l > 1e-6]
    if not es:
        return None
    bins: dict[int, float] = {}
    for edge, edge_len in es:
        # 折叠到 0-90 度，兼容主轴与正交轴。
        a = angle_deg(edge) % 90.0
        b = int(round(a / 5.0))
        bins[b] = bins.get(b, 0.0) + edge_len
    best_bin = max(bins, key=bins.get)
    return float((best_bin * 5.0) % 90.0)


def fit_line_to_points(points, fallback_line, cfg: MacroEdgeConfig, dominant_angle_deg=None):
    pts = [np.asarray(p, dtype=float) for p in points]
    reliable = len(pts) >= cfg.fit_min_points
    if reliable:
        arr = np.vstack(pts)
        center = arr.mean(axis=0)
        cov = np.cov((arr - center).T)
        try:
            vals, vecs = np.linalg.eigh(cov)
            direction = vecs[:, int(np.argmax(vals))]
        except Exception:
            direction = unit_direction(fallback_line)
            reliable = False
        if float(np.linalg.norm(direction)) <= 1e-9:
            direction = unit_direction(fallback_line)
            reliable = False
    else:
        center = (np.asarray(fallback_line[0], dtype=float) + np.asarray(fallback_line[1], dtype=float)) * 0.5
        direction = unit_direction(fallback_line)

    target, used_prior = _soft_prior_direction(direction, dominant_angle_deg, cfg)
    direction = target
    edge_dir = unit_direction(fallback_line)
    if float(np.dot(direction, edge_dir)) < 0:
        direction = -direction

    projections = [float(np.dot(np.asarray(p, dtype=float) - center, direction)) for p in [fallback_line[0], fallback_line[1]]]
    lo, hi = min(projections), max(projections)
    if hi - lo <= 1e-6:
        lo, hi = -length(fallback_line) * 0.5, length(fallback_line) * 0.5
    line = [(float(center[0] + direction[0] * lo), float(center[1] + direction[1] * lo)), (float(center[0] + direction[0] * hi), float(center[1] + direction[1] * hi))]
    rms = _rms_distance(points, line) if points else float("inf")
    reliable = bool(reliable and rms <= cfg.fit_max_rms_px)
    return {
        "line": line,
        "rms_px": float(rms),
        "reliable": reliable,
        "dominant_soft_prior_used": used_prior,
        "dominant_soft_prior_target_deg": None if not used_prior else float(angle_deg(line)),
    }


def _coerce_config(config) -> MacroEdgeConfig:
    if isinstance(config, MacroEdgeConfig):
        return config
    if config is None:
        return MacroEdgeConfig()
    return MacroEdgeConfig(
        simplify_tolerance_px=float(getattr(config, "macro_simplify_tolerance_px", MacroEdgeConfig.simplify_tolerance_px)),
        min_edge_length_px=float(getattr(config, "macro_min_edge_length_px", MacroEdgeConfig.min_edge_length_px)),
        collinear_merge_angle_deg=float(getattr(config, "macro_collinear_merge_angle_deg", MacroEdgeConfig.collinear_merge_angle_deg)),
        fit_max_rms_px=float(getattr(config, "macro_fit_max_rms_px", MacroEdgeConfig.fit_max_rms_px)),
        fit_min_points=int(getattr(config, "macro_fit_min_points", MacroEdgeConfig.fit_min_points)),
        dominant_angle_tolerance_deg=float(getattr(config, "dominant_angle_tolerance_deg", MacroEdgeConfig.dominant_angle_tolerance_deg)),
        dominant_snap_strength=float(getattr(config, "dominant_snap_strength", MacroEdgeConfig.dominant_snap_strength)),
        max_merge_passes=int(getattr(config, "macro_max_merge_passes", MacroEdgeConfig.max_merge_passes)),
    )


def _remove_duplicate_points(points, eps=1e-6):
    result = []
    for point in points:
        if not result or point_distance(point, result[-1]) > eps:
            result.append((float(point[0]), float(point[1])))
    if len(result) > 1 and point_distance(result[0], result[-1]) <= eps:
        result.pop()
    return result


def _remove_short_edges(points, min_len):
    pts = open_ring(points)
    if len(pts) <= 3:
        return pts
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for i, edge in enumerate(edges(pts)):
            if length(edge) < min_len:
                pts.pop((i + 1) % len(pts))
                changed = True
                break
    return pts


def _douglas_peucker_closed(points, tolerance):
    pts = open_ring(points)
    if len(pts) <= 3:
        return pts
    start = min(range(len(pts)), key=lambda i: (pts[i][0], pts[i][1]))
    seq = pts[start:] + pts[:start] + [pts[start]]
    simplified = _douglas_peucker_open(seq, tolerance)
    return _remove_duplicate_points(simplified[:-1])


def _douglas_peucker_open(points, tolerance):
    if len(points) <= 2:
        return list(points)
    line = (points[0], points[-1])
    distances = [abs(signed_distance_to_line(p, line)) for p in points[1:-1]]
    if not distances:
        return list(points)
    max_i = int(np.argmax(distances)) + 1
    if distances[max_i - 1] <= tolerance:
        return [points[0], points[-1]]
    left = _douglas_peucker_open(points[: max_i + 1], tolerance)
    right = _douglas_peucker_open(points[max_i:], tolerance)
    return left[:-1] + right


def _merge_near_collinear(points, cfg: MacroEdgeConfig):
    pts = open_ring(points)
    for _ in range(cfg.max_merge_passes):
        if len(pts) <= 3:
            break
        remove_at = None
        for i in range(len(pts)):
            prev = pts[i - 1]
            curr = pts[i]
            nxt = pts[(i + 1) % len(pts)]
            diff = angle_diff_deg(angle_deg((prev, curr)), angle_deg((curr, nxt)))
            if diff <= cfg.collinear_merge_angle_deg:
                remove_at = i
                break
        if remove_at is None:
            break
        pts.pop(remove_at)
    return pts


def _assign_raw_points_to_macro_edges(raw, macro):
    assignments = [[] for _ in edges(macro)]
    macro_edges = edges(macro)
    if not assignments:
        return assignments
    for p in raw:
        distances = [abs(signed_distance_to_line(p, e)) for e in macro_edges]
        idx = int(np.argmin(distances))
        assignments[idx].append(p)
    for idx, edge in enumerate(macro_edges):
        if len(assignments[idx]) < 2:
            assignments[idx].extend([edge[0], edge[1]])
    return assignments


def _soft_prior_direction(direction, dominant_angle_deg, cfg: MacroEdgeConfig):
    d = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(d)) or 1.0
    d = d / norm
    if dominant_angle_deg is None:
        return d, False
    current = math.degrees(math.atan2(d[1], d[0])) % 180.0
    targets = [dominant_angle_deg % 180.0, (dominant_angle_deg + 90.0) % 180.0]
    best = min(targets, key=lambda a: angle_diff_deg(current, a))
    if angle_diff_deg(current, best) > cfg.dominant_angle_tolerance_deg:
        return d, False
    rad = math.radians(best)
    target = np.array([math.cos(rad), math.sin(rad)], dtype=float)
    if float(np.dot(d, target)) < 0:
        target = -target
    mixed = d * (1.0 - cfg.dominant_snap_strength) + target * cfg.dominant_snap_strength
    mixed = mixed / (float(np.linalg.norm(mixed)) or 1.0)
    return mixed, True


def _rms_distance(points, line):
    if not points:
        return float("inf")
    vals = [signed_distance_to_line(p, line) for p in points]
    return float((sum(v * v for v in vals) / max(len(vals), 1)) ** 0.5)
