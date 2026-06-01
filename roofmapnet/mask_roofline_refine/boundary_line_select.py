import math

import numpy as np

from roofmapnet.roofline_only.line_geometry import line_angle_deg, line_length


def _mask_stats(points, mask_binary, num_samples):
    p1, p2 = np.asarray(points[0], dtype=float), np.asarray(points[1], dtype=float)
    pts = p1[None, :] + np.linspace(0.0, 1.0, num_samples)[:, None] * (p2 - p1)[None, :]
    h, w = mask_binary.shape[:2]
    xs = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
    values = mask_binary[ys, xs]
    midpoint = pts[len(pts) // 2]
    mid_x = int(np.clip(round(midpoint[0]), 0, w - 1))
    mid_y = int(np.clip(round(midpoint[1]), 0, h - 1))
    return float(values.mean()), bool(mask_binary[mid_y, mid_x])


def select_boundary_rooflines(
    rooflines,
    scores,
    mask_polygon,
    mask_binary,
    min_score=0.20,
    min_length=8.0,
    max_boundary_dist=15.0,
    min_mask_ratio=0.3,
    max_inside_far_ratio=0.7,
    num_samples=32,
):
    from shapely.geometry import LineString, Point

    boundary = mask_polygon.boundary
    output = []
    for roofline, score in zip(rooflines, scores):
        item = dict(roofline)
        points = item["points"]
        line = LineString(points)
        length = float(line_length(points))
        boundary_dist = float(line.distance(boundary))
        endpoint_dist = [float(Point(p).distance(boundary)) for p in points]
        mask_ratio, midpoint_inside = _mask_stats(points, mask_binary, num_samples)
        outside_ratio = 1.0 - mask_ratio
        near_boundary = boundary_dist <= max_boundary_dist or min(endpoint_dist) <= max_boundary_dist
        internal = midpoint_inside and mask_ratio >= max_inside_far_ratio and boundary_dist > max_boundary_dist
        if score < min_score or length < min_length:
            role = "uncertain"
        elif internal:
            role = "internal_roofline_candidate"
        elif mask_ratio < min_mask_ratio and min(endpoint_dist) > max_boundary_dist:
            role = "outside_noise"
        elif near_boundary and mask_ratio >= min_mask_ratio:
            role = "boundary_roofline_candidate"
        else:
            role = "uncertain"
        dist_score = max(0.0, 1.0 - boundary_dist / max(max_boundary_dist, 1.0))
        likelihood = 0.45 * float(score) + 0.25 * dist_score + 0.20 * min(length / 80.0, 1.0) + 0.10 * (1.0 - abs(mask_ratio - 0.5))
        item.update(
            {
                "score": float(score),
                "length": length,
                "angle_deg": float(line_angle_deg(points)),
                "distance_to_mask_boundary": boundary_dist,
                "endpoint_distance_to_boundary": endpoint_dist,
                "mask_ratio": mask_ratio,
                "outside_ratio": outside_ratio,
                "midpoint_inside_mask": midpoint_inside,
                "boundary_likelihood": float(max(0.0, min(likelihood, 1.0))),
                "candidate_role": role,
            }
        )
        output.append(item)
    return output
