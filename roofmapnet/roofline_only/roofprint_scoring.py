import math


def _clamp01(value):
    return max(0.0, min(float(value), 1.0))


def _bbox_area(bounds):
    return max(float(bounds[2] - bounds[0]), 0.0) * max(float(bounds[3] - bounds[1]), 0.0)


def score_outer_footprint_polygon(
    polygon,
    roofline_edges,
    closure_edges,
    outer_envelope_polygon=None,
    all_candidate_points=None,
    support_dist: float = 6.0,
    min_area_ratio_to_envelope: float = 0.20,
    min_bbox_coverage_ratio: float = 0.30,
    max_bridge_length_ratio: float = 0.50,
):
    try:
        from shapely.geometry import LineString, Point
        from shapely.ops import unary_union
    except ImportError as exc:
        raise RuntimeError("Shapely is required for roofprint scoring.") from exc

    roof_lines = [LineString(e["points"]) for e in roofline_edges if e.get("generated_by", "roofmapnet") == "roofmapnet"]
    closure_lines = [LineString(e["points"]) for e in closure_edges]
    roof_union = unary_union(roof_lines) if roof_lines else None
    closure_union = unary_union(closure_lines) if closure_lines else None
    boundary = polygon.boundary
    perimeter = float(polygon.length)
    area = float(polygon.area)
    compactness = float(4.0 * math.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0

    coords = list(polygon.exterior.coords)
    boundary_supported = float(boundary.intersection(roof_union.buffer(support_dist)).length) if roof_union is not None else 0.0
    closure_supported = float(boundary.intersection(closure_union.buffer(support_dist)).length) if closure_union is not None else 0.0
    sample_count = max(16, min(128, int(perimeter / max(support_dist, 1.0)) + 1))
    distances = [
        boundary.interpolate(i / sample_count, normalized=True).distance(roof_union)
        for i in range(sample_count)
    ] if roof_union is not None else []

    support_ratio = boundary_supported / perimeter if perimeter > 0 else 0.0
    closure_ratio = closure_supported / perimeter if perimeter > 0 else 0.0
    mean_dist = float(sum(distances) / len(distances)) if distances else float("inf")
    num_vertices = max(len(coords) - 1, 0)
    envelope_area = float(outer_envelope_polygon.area) if outer_envelope_polygon is not None else 0.0
    envelope_bbox_area = _bbox_area(outer_envelope_polygon.bounds) if outer_envelope_polygon is not None else 0.0
    area_ratio = area / envelope_area if envelope_area > 0 else 0.0
    bbox_area = _bbox_area(polygon.bounds)
    bbox_coverage = bbox_area / envelope_bbox_area if envelope_bbox_area > 0 else 0.0
    centroid_distance = float(polygon.centroid.distance(outer_envelope_polygon.centroid)) if outer_envelope_polygon is not None else float("inf")
    points = list(all_candidate_points or [])
    buffered_polygon = polygon.buffer(support_dist)
    covered = [buffered_polygon.covers(Point(p)) for p in points]
    contains_points_ratio = float(sum(covered) / len(covered)) if covered else 0.0
    endpoint_points = points[::3] + points[1::3]
    endpoint_covered = [buffered_polygon.covers(Point(p)) for p in endpoint_points]
    endpoint_coverage = float(sum(endpoint_covered) / len(endpoint_covered)) if endpoint_covered else 0.0
    is_local_loop = area_ratio < 0.20 or bbox_coverage < 0.30 or contains_points_ratio < 0.25
    compact_score = _clamp01(compactness / 0.55)
    local_loop_penalty = 1.0 if is_local_loop else 0.0
    score = (
        0.25 * support_ratio
        + 0.25 * _clamp01(area_ratio)
        + 0.20 * _clamp01(bbox_coverage)
        + 0.15 * contains_points_ratio
        + 0.10 * compact_score
        - 0.25 * closure_ratio
        - 0.35 * local_loop_penalty
    )
    rejected_reasons = []
    if area_ratio < min_area_ratio_to_envelope:
        rejected_reasons.append("rejected_by_outer_area")
    if bbox_coverage < min_bbox_coverage_ratio:
        rejected_reasons.append("rejected_by_bbox_coverage")
    if closure_ratio > max_bridge_length_ratio:
        rejected_reasons.append("rejected_by_bridge_ratio")
    if contains_points_ratio < 0.25:
        rejected_reasons.append("rejected_by_candidate_point_coverage")
    selected_reason = (
        f"support={support_ratio:.3f}, area_ratio={area_ratio:.3f}, bbox_coverage={bbox_coverage:.3f}, "
        f"candidate_points={contains_points_ratio:.3f}, closure={closure_ratio:.3f}"
    )
    return {
        "score": float(score),
        "selected_reason": selected_reason,
        "area": area,
        "perimeter": perimeter,
        "num_vertices": num_vertices,
        "compactness": compactness,
        "compactness_score": compact_score,
        "bbox": list(map(float, polygon.bounds)),
        "bbox_area": float(bbox_area),
        "boundary_supported_length": float(boundary_supported),
        "boundary_total_length": perimeter,
        "roofline_support_ratio": float(support_ratio),
        "closure_bridge_length_ratio": float(closure_ratio),
        "num_closure_edges_used": int(sum(1 for line in closure_lines if line.distance(boundary) <= support_dist)),
        "mean_boundary_to_roofline_dist": float(mean_dist),
        "valid": bool(polygon.is_valid),
        "area_ratio_to_envelope": float(area_ratio),
        "bbox_coverage_ratio_to_envelope": float(bbox_coverage),
        "centroid_distance_to_envelope_centroid": centroid_distance,
        "contains_candidate_points_ratio": contains_points_ratio,
        "endpoint_coverage_ratio": endpoint_coverage,
        "is_local_loop": bool(is_local_loop),
        "eligible_for_outer_footprint": not rejected_reasons,
        "rejected_reason": ", ".join(rejected_reasons),
    }


def score_roofprint_polygon(polygon, roofline_edges, closure_edges, support_dist: float = 6.0):
    return score_outer_footprint_polygon(polygon, roofline_edges, closure_edges, support_dist=support_dist)
