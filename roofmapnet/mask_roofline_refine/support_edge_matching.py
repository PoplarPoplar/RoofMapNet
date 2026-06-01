from shapely.geometry import LineString

from roofmapnet.roofline_only.line_geometry import angle_diff_deg, line_angle_deg, line_length


def _main_edges(mask_polygon, simplify_tolerance, min_main_edge_length):
    polygon = mask_polygon.simplify(float(simplify_tolerance), preserve_topology=True)
    coords = list(polygon.exterior.coords)
    edges = []
    for index, (a, b) in enumerate(zip(coords[:-1], coords[1:])):
        points = [list(a), list(b)]
        length = line_length(points)
        if length >= min_main_edge_length:
            edges.append({"edge_id": f"main_edge_{index:04d}", "points": points, "length": length, "angle_deg": line_angle_deg(points)})
    return polygon, edges


def match_mask_main_edges_to_support_lines(
    mask_polygon,
    support_lines,
    simplify_tolerance=3.0,
    min_main_edge_length=15.0,
    max_snap_dist=18.0,
    max_angle_diff=20.0,
):
    simplified, edges = _main_edges(mask_polygon, simplify_tolerance, min_main_edge_length)
    matches = []
    for edge in edges:
        edge_geom = LineString(edge["points"])
        candidates = []
        for support in support_lines:
            distance = float(edge_geom.distance(LineString(support["points"])))
            angle_diff = float(angle_diff_deg(edge["angle_deg"], support["angle_deg"]))
            if distance <= max_snap_dist and angle_diff <= max_angle_diff:
                candidates.append((distance, angle_diff, -support.get("outer_boundary_score", 0.0), -support["total_support_length"], -support["mean_score"], support))
        if candidates:
            distance, angle_diff, _, _, _, support = min(candidates)
            matches.append({**edge, "support_line_id": support["support_line_id"], "support_line": support, "distance": distance, "angle_diff": angle_diff, "accepted": True})
        else:
            matches.append({**edge, "support_line_id": None, "support_line": None, "distance": None, "angle_diff": None, "accepted": False, "reject_reason": "no_matching_support_line"})
    return simplified, edges, matches, {
        "num_main_edges": len(edges),
        "num_matched_main_edges": sum(1 for match in matches if match["accepted"]),
        "matched_main_edge_ratio": sum(1 for match in matches if match["accepted"]) / max(len(edges), 1),
    }
