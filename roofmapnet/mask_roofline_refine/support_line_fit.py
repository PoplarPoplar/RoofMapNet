import math

import numpy as np

from roofmapnet.roofline_only.line_geometry import direction_vector, line_angle_deg, line_length


def _cluster(items, key, max_gap):
    groups = []
    for item in sorted(items, key=key):
        value = key(item)
        if not groups or abs(value - groups[-1]["mean"]) > max_gap:
            groups.append({"items": [item], "mean": value})
        else:
            groups[-1]["items"].append(item)
            groups[-1]["mean"] = float(np.mean([key(x) for x in groups[-1]["items"]]))
    return [group["items"] for group in groups]


def fit_boundary_support_lines(
    boundary_rooflines,
    mask_polygon,
    min_score=0.20,
    min_length=8.0,
    angle_bin_size=10.0,
    max_line_dist=10.0,
    min_support_count=2,
    min_total_support_length=20.0,
    max_mean_boundary_dist=12.0,
    min_outer_boundary_score=0.35,
):
    usable = []
    for line in boundary_rooflines:
        if line.get("candidate_role") != "boundary_roofline_candidate":
            continue
        if float(line.get("score", 0.0)) < min_score or float(line.get("length", line_length(line))) < min_length:
            continue
        angle = float(line.get("angle_deg", line_angle_deg(line)))
        direction = direction_vector(line)
        normal = np.array([-direction[1], direction[0]], dtype=float)
        center = np.asarray(line["points"], dtype=float).mean(axis=0)
        usable.append({**line, "_angle": angle, "_rho": float(np.dot(center, normal))})
    angle_groups = {}
    for line in usable:
        angle_key = int(round(line["_angle"] / angle_bin_size)) % max(int(round(180.0 / angle_bin_size)), 1)
        angle_groups.setdefault(angle_key, []).append(line)
    support_lines = []
    rejected = 0
    rejected_non_outer = 0
    for lines in angle_groups.values():
        for cluster in _cluster(lines, lambda line: line["_rho"], max_line_dist):
            total_length = float(sum(line_length(line) for line in cluster))
            if len(cluster) < min_support_count or total_length < min_total_support_length:
                rejected += 1
                continue
            weights = np.asarray([max(line_length(line) * float(line.get("score", 0.0)), 1e-6) for line in cluster])
            angles = np.deg2rad(np.asarray([line["_angle"] for line in cluster]) * 2.0)
            angle = math.degrees(math.atan2(float(np.sum(weights * np.sin(angles))), float(np.sum(weights * np.cos(angles))))) / 2.0
            angle %= 180.0
            direction = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
            normal = np.array([-direction[1], direction[0]])
            points = np.asarray([point for line in cluster for point in line["points"]], dtype=float)
            rho = float(np.average(points @ normal, weights=np.repeat(weights, 2)))
            projections = points @ direction
            p1 = rho * normal + float(projections.min()) * direction
            p2 = rho * normal + float(projections.max()) * direction
            mean_boundary_dist = float(np.mean([line.get("distance_to_mask_boundary", float("inf")) for line in cluster]))
            mean_mask_ratio = float(np.mean([line.get("mask_ratio", 0.0) for line in cluster]))
            boundary_dist_score = max(0.0, 1.0 - mean_boundary_dist / max(max_mean_boundary_dist, 1.0))
            mask_transition_score = max(0.0, 1.0 - abs(mean_mask_ratio - 0.5) * 2.0)
            outer_boundary_score = 0.70 * boundary_dist_score + 0.30 * mask_transition_score
            if mean_boundary_dist > max_mean_boundary_dist and outer_boundary_score < min_outer_boundary_score:
                rejected_non_outer += 1
                continue
            support_lines.append(
                {
                    "support_line_id": f"support_line_{len(support_lines):04d}",
                    "points": [p1.tolist(), p2.tolist()],
                    "fitted_segment": [p1.tolist(), p2.tolist()],
                    "angle_deg": angle,
                    "rho": rho,
                    "support_count": len(cluster),
                    "total_support_length": total_length,
                    "mean_score": float(np.mean([line.get("score", 0.0) for line in cluster])),
                    "mean_boundary_dist": mean_boundary_dist,
                    "mean_mask_ratio": mean_mask_ratio,
                    "outer_boundary_score": float(outer_boundary_score),
                    "source_roofline_ids": [line["line_id"] for line in cluster],
                    "is_boundary_support": True,
                    "candidate_role": "support_line",
                }
            )
    support_lines.sort(key=lambda line: (line["outer_boundary_score"], line["total_support_length"]), reverse=True)
    return support_lines, {
        "num_boundary_rooflines": len(boundary_rooflines),
        "num_usable_rooflines": len(usable),
        "num_support_lines": len(support_lines),
        "num_rejected_weak_clusters": rejected,
        "num_rejected_non_outer_clusters": rejected_non_outer,
        "max_mean_boundary_dist": float(max_mean_boundary_dist),
        "min_outer_boundary_score": float(min_outer_boundary_score),
    }
