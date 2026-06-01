import numpy as np

from roofmapnet.roofline_only.line_geometry import infinite_line_intersection


def _largest_polygon(geometry):
    if geometry.geom_type == "Polygon":
        return geometry
    polygons = [item for item in getattr(geometry, "geoms", []) if item.geom_type == "Polygon"]
    return max(polygons, key=lambda item: item.area) if polygons else None


def _edge_line(match):
    return match["support_line"]["points"] if match.get("accepted") else match["points"]


def rebuild_polygon_with_support_lines(
    mask_polygon,
    main_edges,
    support_edge_matches,
    max_vertex_shift=30.0,
    preserve_unmatched_edges=True,
    fix_invalid=True,
):
    from shapely.geometry import Polygon

    if len(main_edges) < 3:
        return mask_polygon, {"fallback_used": True, "warnings": ["too few main edges"], "num_main_edges": len(main_edges), "num_edges_matched_to_support_lines": 0}
    original = [np.asarray(edge["points"][0], dtype=float) for edge in main_edges]
    rebuilt = []
    recomputed = 0
    shifts = []
    for index, current in enumerate(support_edge_matches):
        previous = support_edge_matches[index - 1]
        intersection = infinite_line_intersection(_edge_line(previous), _edge_line(current))
        point = np.asarray(intersection, dtype=float) if intersection is not None else original[index]
        shift = float(np.linalg.norm(point - original[index]))
        if shift > max_vertex_shift:
            point = original[index]
        elif intersection is not None and (previous.get("accepted") or current.get("accepted")):
            recomputed += 1
        shifts.append(float(np.linalg.norm(point - original[index])))
        rebuilt.append(point.tolist())
    polygon = Polygon(rebuilt)
    warnings = []
    fallback = False
    if not polygon.is_valid and fix_invalid:
        warnings.append("support polygon invalid; attempting buffer(0)")
        polygon = _largest_polygon(polygon.buffer(0))
    if polygon is None or not polygon.is_valid or polygon.area <= 0:
        warnings.append("support polygon fallback to simplified mask")
        polygon = mask_polygon.simplify(3.0, preserve_topology=True)
        fallback = True
    return polygon, {
        "num_main_edges": len(main_edges),
        "num_edges_matched_to_support_lines": sum(1 for match in support_edge_matches if match["accepted"]),
        "num_vertices_recomputed_by_intersection": recomputed,
        "mean_vertex_shift": float(np.mean(shifts)) if shifts else 0.0,
        "max_vertex_shift": max(shifts, default=0.0),
        "area_before": float(mask_polygon.area),
        "area_after": float(polygon.area),
        "area_change_ratio": abs(float(polygon.area - mask_polygon.area)) / max(float(mask_polygon.area), 1e-6),
        "fallback_used": fallback,
        "warnings": warnings,
    }
