import math
from typing import Optional

import numpy as np
from skimage import io

from roofmapnet.roofline_only.line_geometry import (
    angle_diff_deg,
    convex_hull,
    distance_to_polyline,
    line_points,
)


def _dominant_angles(candidates, top_k=2):
    bins = {}
    for c in candidates:
        angle = float(c.get("angle_deg", 0.0))
        key = round(angle / 10.0) * 10.0
        bins[key] = bins.get(key, 0.0) + float(c.get("length", 0.0)) * max(float(c.get("score", 0.0)), 0.01)
    return [k % 180.0 for k, _ in sorted(bins.items(), key=lambda kv: kv[1], reverse=True)[:top_k]]


def _load_mask(mask):
    if mask is None:
        return None
    if isinstance(mask, (str, bytes)):
        mask = io.imread(mask)
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)
    threshold = 0.5 if arr.max() <= 1.0 else 127
    return arr > threshold


def _mask_stats_for_line(points, mask_bool, samples=32):
    if mask_bool is None:
        return None
    h, w = mask_bool.shape[:2]
    p1, p2 = np.asarray(points[0], dtype=float), np.asarray(points[1], dtype=float)
    ts = np.linspace(0, 1, samples)
    pts = p1[None, :] + ts[:, None] * (p2 - p1)[None, :]
    xs = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
    inside = mask_bool[ys, xs]
    return float(inside.mean())


def score_outer_boundary_likelihood(
    candidates,
    image_shape: Optional[tuple] = None,
    mask=None,
    use_mask_for_labeling: bool = False,
):
    if not candidates:
        return []
    scored = [dict(c) for c in candidates]
    lengths = np.asarray([c.get("length", 0.0) for c in scored], dtype=float)
    scores = np.asarray([c.get("score", 0.0) for c in scored], dtype=float)
    max_len = float(lengths.max()) if len(lengths) else 1.0
    max_score = float(scores.max()) if len(scores) else 1.0
    points = []
    for c in scored:
        p1, p2 = line_points(c)
        points.extend([p1, p2])
    hull = convex_hull(points)
    dom_angles = _dominant_angles(scored)

    centers = np.asarray(
        [[(c["points"][0][0] + c["points"][1][0]) / 2.0, (c["points"][0][1] + c["points"][1][1]) / 2.0] for c in scored],
        dtype=float,
    )
    centroid = centers.mean(axis=0)
    radial = np.linalg.norm(centers - centroid[None, :], axis=1)
    radial_max = float(radial.max()) if len(radial) and radial.max() > 0 else 1.0
    mask_bool = _load_mask(mask) if use_mask_for_labeling else None

    for i, c in enumerate(scored):
        p1, p2 = line_points(c)
        mid = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
        hull_dist = distance_to_polyline(mid, hull, closed=True) if len(hull) >= 3 else 0.0
        if image_shape:
            diag = math.hypot(float(image_shape[1]), float(image_shape[0]))
        else:
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
        hull_score = max(0.0, 1.0 - hull_dist / max(diag * 0.08, 1.0))
        length_score = min(float(c.get("length", 0.0)) / max(max_len, 1.0), 1.0)
        conf_score = min(float(c.get("score", 0.0)) / max(max_score, 1e-6), 1.0)
        angle_score = 1.0
        if dom_angles:
            angle_score = max(0.0, 1.0 - min(angle_diff_deg(c.get("angle_deg", 0.0), a) for a in dom_angles) / 45.0)
        center_penalty = 1.0 - min(radial[i] / radial_max, 1.0)

        likelihood = 0.34 * length_score + 0.24 * conf_score + 0.24 * hull_score + 0.18 * angle_score
        likelihood -= 0.18 * center_penalty * (1.0 - length_score)

        mask_ratio = None
        if mask_bool is not None:
            mask_ratio = _mask_stats_for_line(c["points"], mask_bool)
            c["mask_inside_ratio"] = mask_ratio
            if mask_ratio < 0.05:
                likelihood -= 0.25
            elif mask_ratio > 0.95:
                likelihood -= 0.08
            else:
                likelihood += 0.12

        likelihood = float(max(0.0, min(1.0, likelihood)))
        c["outer_boundary_likelihood"] = likelihood
        if likelihood >= 0.62:
            role = "outer_boundary_candidate"
        elif likelihood <= 0.25 or (mask_ratio is not None and mask_ratio < 0.05):
            role = "noise_candidate"
        elif likelihood <= 0.42:
            role = "internal_candidate"
        else:
            role = "uncertain"
        c["candidate_role"] = role
    return scored

