import numpy as np

from roofmapnet.roofline_only.line_geometry import angle_diff_deg, direction_vector, line_angle_deg, line_length


def _polygon_edges(polygon):
    coords = list(polygon.exterior.coords)
    return [
        {"edge_id": f"mask_edge_{i:04d}", "points": [list(coords[i]), list(coords[i + 1])]}
        for i in range(len(coords) - 1)
    ]


def _overlap_ratio(edge, roofline):
    origin = np.asarray(edge["points"][0], dtype=float)
    direction = direction_vector(edge)
    edge_values = [float(np.dot(np.asarray(p) - origin, direction)) for p in edge["points"]]
    line_values = [float(np.dot(np.asarray(p) - origin, direction)) for p in roofline["points"]]
    edge_min, edge_max = min(edge_values), max(edge_values)
    line_min, line_max = min(line_values), max(line_values)
    overlap = max(0.0, min(edge_max, line_max) - max(edge_min, line_min))
    return overlap / max(edge_max - edge_min, 1e-6)


def match_mask_edges_to_rooflines(
    mask_polygon,
    boundary_rooflines,
    scores,
    max_snap_dist=15.0,
    max_angle_diff=20.0,
    min_overlap_ratio=0.25,
    min_roofline_score=0.20,
):
    from shapely.geometry import LineString

    edges = _polygon_edges(mask_polygon)
    matches = []
    used_ids = set()
    for edge in edges:
        edge_geom = LineString(edge["points"])
        edge_angle = line_angle_deg(edge)
        accepted = []
        rejected = []
        for roofline, score in zip(boundary_rooflines, scores):
            distance = float(edge_geom.distance(LineString(roofline["points"])))
            angle_diff = float(angle_diff_deg(edge_angle, roofline.get("angle_deg", line_angle_deg(roofline))))
            overlap = float(_overlap_ratio(edge, roofline))
            reasons = []
            if score < min_roofline_score:
                reasons.append("score")
            if distance > max_snap_dist:
                reasons.append("distance")
            if angle_diff > max_angle_diff:
                reasons.append("angle")
            if overlap < min_overlap_ratio:
                reasons.append("overlap")
            candidate = {
                "edge_id": edge["edge_id"],
                "edge_points": edge["points"],
                "matched_roofline_id": roofline["line_id"],
                "roofline_points": roofline["points"],
                "distance": distance,
                "angle_diff": angle_diff,
                "overlap_ratio": overlap,
                "score": float(score),
                "accepted": not reasons,
                "reject_reason": ",".join(reasons),
            }
            (accepted if not reasons else rejected).append(candidate)
        if accepted:
            best = max(
                accepted,
                key=lambda c: (c["overlap_ratio"], c["score"], -c["distance"], -c["angle_diff"]),
            )
            used_ids.add(best["matched_roofline_id"])
            matches.append(best)
        else:
            matches.append(
                {
                    "edge_id": edge["edge_id"],
                    "edge_points": edge["points"],
                    "matched_roofline_id": None,
                    "roofline_points": None,
                    "distance": None,
                    "angle_diff": None,
                    "overlap_ratio": None,
                    "score": None,
                    "accepted": False,
                    "reject_reason": "no_matching_boundary_roofline",
                }
            )
    report = {
        "num_mask_edges": len(edges),
        "num_matched_edges": sum(1 for m in matches if m["accepted"]),
        "num_unmatched_edges": sum(1 for m in matches if not m["accepted"]),
        "used_roofline_ids": sorted(used_ids),
    }
    return matches, report
