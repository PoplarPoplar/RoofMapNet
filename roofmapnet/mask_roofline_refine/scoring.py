import numpy as np


def _mean_boundary_distance(source, target, samples=128):
    distances = [
        source.boundary.interpolate(i / samples, normalized=True).distance(target.boundary)
        for i in range(samples)
    ]
    return float(np.mean(distances)) if distances else 0.0


def score_refined_roofprint(mask_polygon, refined_polygon, boundary_rooflines, refinement_report, support_dist=6.0):
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    intersection = float(mask_polygon.intersection(refined_polygon).area)
    union = float(mask_polygon.union(refined_polygon).area)
    lines = [LineString(line["points"]) for line in boundary_rooflines]
    roof_union = unary_union(lines) if lines else None
    perimeter = float(refined_polygon.length)
    supported = float(refined_polygon.boundary.intersection(roof_union.buffer(support_dist)).length) if roof_union is not None else 0.0
    shifts = [
        refined_polygon.boundary.interpolate(i / 128, normalized=True).distance(mask_polygon.boundary)
        for i in range(128)
    ]
    metrics = {
        "generation_method": "mask_guided_roofline_refinement",
        "area": float(refined_polygon.area),
        "perimeter": perimeter,
        "num_vertices": max(len(refined_polygon.exterior.coords) - 1, 0),
        "valid": bool(refined_polygon.is_valid),
        "iou_with_mask": intersection / union if union > 0 else 0.0,
        "area_change_ratio": abs(float(refined_polygon.area - mask_polygon.area)) / max(float(mask_polygon.area), 1e-6),
        "mean_boundary_shift": float(np.mean(shifts)) if shifts else 0.0,
        "max_boundary_shift": max(shifts, default=0.0),
        "roofline_support_ratio": supported / perimeter if perimeter > 0 else 0.0,
        "refined_edge_ratio": refinement_report["num_edges_refined"] / max(refinement_report["num_edges_total"], 1),
        "used_roofline_count": len(refinement_report["used_roofline_ids"]),
    }
    warnings = []
    if metrics["area_change_ratio"] > 0.30:
        warnings.append("area_change_ratio > 0.3")
    if metrics["max_boundary_shift"] > 30.0:
        warnings.append("max_boundary_shift > 30")
    if metrics["roofline_support_ratio"] < 0.15:
        warnings.append("roofline_support_ratio too low")
    if not metrics["valid"]:
        warnings.append("polygon invalid")
    if metrics["used_roofline_count"] < 2:
        warnings.append("too few rooflines used")
    metrics["warnings"] = warnings
    return metrics


def _polygon_metrics(mask_polygon, polygon, support_lines, boundary_rooflines, matched_ratio, support_dist=6.0):
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    perimeter = float(polygon.length)
    support_union = unary_union([LineString(line["points"]) for line in support_lines]) if support_lines else None
    roof_union = unary_union([LineString(line["points"]) for line in boundary_rooflines]) if boundary_rooflines else None
    distances = [
        polygon.boundary.interpolate(index / 128, normalized=True).distance(support_union)
        for index in range(128)
    ] if support_union is not None else []
    support_length = float(polygon.boundary.intersection(support_union.buffer(support_dist)).length) if support_union is not None else 0.0
    roof_length = float(polygon.boundary.intersection(roof_union.buffer(support_dist)).length) if roof_union is not None else 0.0
    coords = list(polygon.exterior.coords)
    lengths = [
        float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
        for a, b in zip(coords[:-1], coords[1:])
    ]
    straightness = sum(length for length in lengths if length >= 15.0) / max(sum(lengths), 1e-6)
    return {
        "area_change_ratio": abs(float(polygon.area - mask_polygon.area)) / max(float(mask_polygon.area), 1e-6),
        "num_vertices": max(len(coords) - 1, 0),
        "boundary_straightness_score": float(straightness),
        "support_line_alignment_score": support_length / perimeter if perimeter > 0 else 0.0,
        "mean_distance_to_support_lines": float(np.mean(distances)) if distances else None,
        "roofline_support_ratio": roof_length / perimeter if perimeter > 0 else 0.0,
        "matched_main_edge_ratio": float(matched_ratio),
        "valid": bool(polygon.is_valid),
    }


def compare_old_and_support_refinement(
    mask_polygon,
    old_refined_polygon,
    support_refined_polygon,
    support_lines,
    boundary_rooflines,
    matched_main_edge_ratio=0.0,
):
    old = _polygon_metrics(mask_polygon, old_refined_polygon, support_lines, boundary_rooflines, 0.0)
    support = _polygon_metrics(mask_polygon, support_refined_polygon, support_lines, boundary_rooflines, matched_main_edge_ratio)
    warnings = []
    if not support["valid"]:
        warnings.append("support refined polygon invalid")
    if support["area_change_ratio"] > 0.30:
        warnings.append("support refined area_change_ratio > 0.3")
    if support["support_line_alignment_score"] < 0.15:
        warnings.append("support line alignment too low")
    if matched_main_edge_ratio < 0.15:
        warnings.append("too few main edges matched")
    return {
        "generation_method": "mask_guided_support_line_refinement",
        "old_edge_refined": old,
        "support_refined": support,
        "support_refined_straighter_than_old": support["boundary_straightness_score"] > old["boundary_straightness_score"],
        "support_refined_better_aligned_than_old": support["support_line_alignment_score"] > old["support_line_alignment_score"],
        "warnings": warnings,
    }
