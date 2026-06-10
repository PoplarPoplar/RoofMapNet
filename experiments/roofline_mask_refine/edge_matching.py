from .geometry_utils import (
    angle_deg,
    angle_diff_deg,
    edges,
    infinite_line_intersection,
    length,
    normal_distance,
    point_distance,
    projection_metrics,
)


def _expected_shift(edge_index, candidate_line, base_edges):
    prev_edge = base_edges[edge_index - 1]
    next_edge = base_edges[(edge_index + 1) % len(base_edges)]
    base_a = infinite_line_intersection(prev_edge, base_edges[edge_index]) or base_edges[edge_index][0]
    base_b = infinite_line_intersection(base_edges[edge_index], next_edge) or base_edges[edge_index][1]
    new_a = infinite_line_intersection(prev_edge, candidate_line)
    new_b = infinite_line_intersection(candidate_line, next_edge)
    if new_a is None or new_b is None:
        return float("inf")
    return max(point_distance(base_a, new_a), point_distance(base_b, new_b))


def score_line_for_edge(edge, roofline, edge_index, base_edges, config):
    line = roofline["points"]
    edge_len = max(length(edge), 1e-9)
    line_len = length(line)
    edge_angle = angle_deg(edge)
    diff = angle_diff_deg(edge_angle, roofline.get("angle_deg", angle_deg(line)))
    dist = normal_distance(edge, line)
    overlap, gap = projection_metrics(edge, line)
    len_ratio = line_len / edge_len
    expected_shift = _expected_shift(edge_index, line, base_edges)

    reject = []
    if diff > config.max_angle_diff_deg:
        reject.append("angle_diff")
    if dist > config.max_snap_distance_px:
        reject.append("normal_distance")
    if overlap < config.min_overlap_ratio:
        reject.append("projection_overlap")
    if len_ratio < config.min_line_length_ratio:
        reject.append("line_length")
    if expected_shift > config.max_vertex_shift_px:
        reject.append("expected_vertex_shift")

    angle_score = max(0.0, 1.0 - diff / max(config.max_angle_diff_deg, 1e-9))
    dist_score = max(0.0, 1.0 - dist / max(config.max_snap_distance_px, 1e-9))
    overlap_score = min(1.0, overlap)
    len_score = min(1.0, len_ratio)
    raw_score = min(1.0, max(0.0, float(roofline.get("score", 0.5))))
    final = 0.25 * angle_score + 0.25 * dist_score + 0.25 * overlap_score + 0.15 * len_score + 0.10 * raw_score
    if final < config.min_final_score:
        reject.append("final_score")

    return {
        "edge_index": int(edge_index),
        "roofline_index": roofline.get("roofline_index"),
        "matched_roofline_index": roofline.get("roofline_index"),
        "support_line": line,
        "angle_diff_deg": float(diff),
        "normal_distance_px": float(dist),
        "overlap_ratio": float(overlap),
        "projection_gap_px": float(gap),
        "line_length_px": float(line_len),
        "line_length_ratio": float(len_ratio),
        "score_raw": float(roofline.get("score", 0.0)),
        "expected_vertex_shift_px": float(expected_shift),
        "final_score": float(final),
        "accepted": not reject,
        "reject_reason": ",".join(reject) if reject else None,
    }


def match_edges_to_rooflines(base_polygon_px, rooflines, config):
    base_edges = edges(base_polygon_px)
    matches = []
    for idx, edge in enumerate(base_edges):
        scored = [score_line_for_edge(edge, line, idx, base_edges, config) for line in rooflines]
        scored.sort(key=lambda item: item["final_score"], reverse=True)
        best = scored[0] if scored else None
        if best and best["accepted"]:
            matches.append({**best, "source": "roofline", "all_candidate_count": len(scored)})
        else:
            reason = best["reject_reason"] if best else "no_rooflines"
            matches.append(
                {
                    "edge_index": int(idx),
                    "source": "unmatched",
                    "matched_roofline_index": None,
                    "support_line": None,
                    "angle_diff_deg": best["angle_diff_deg"] if best else None,
                    "normal_distance_px": best["normal_distance_px"] if best else None,
                    "overlap_ratio": best["overlap_ratio"] if best else None,
                    "projection_gap_px": best["projection_gap_px"] if best else None,
                    "line_length_px": best["line_length_px"] if best else None,
                    "line_length_ratio": best["line_length_ratio"] if best else None,
                    "score_raw": best["score_raw"] if best else None,
                    "expected_vertex_shift_px": best["expected_vertex_shift_px"] if best else None,
                    "final_score": best["final_score"] if best else None,
                    "reject_reason": reason,
                    "all_candidate_count": len(scored),
                }
            )
    return matches
