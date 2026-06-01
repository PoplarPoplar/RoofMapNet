import numpy as np

from roofmapnet.roofline_only.line_geometry import direction_vector


def _largest_polygon(geometry):
    if geometry.is_empty:
        return None
    if geometry.geom_type == "Polygon":
        return geometry
    polygons = [g for g in getattr(geometry, "geoms", []) if g.geom_type == "Polygon"]
    return max(polygons, key=lambda g: g.area) if polygons else None


def refine_mask_polygon_with_rooflines(
    mask_polygon,
    edge_matches,
    max_vertex_shift=20.0,
    preserve_topology=True,
    fix_invalid=True,
):
    from shapely.geometry import Polygon

    coords = np.asarray(mask_polygon.exterior.coords[:-1], dtype=float)
    proposals = [[] for _ in range(len(coords))]
    edge_shifts = []
    used_ids = set()
    for i, match in enumerate(edge_matches):
        if not match.get("accepted"):
            proposals[i].append(coords[i])
            proposals[(i + 1) % len(coords)].append(coords[(i + 1) % len(coords)])
            continue
        edge = np.asarray(match["edge_points"], dtype=float)
        roofline = np.asarray(match["roofline_points"], dtype=float)
        direction = direction_vector(match["edge_points"])
        normal = np.array([-direction[1], direction[0]], dtype=float)
        shift = float(np.dot(roofline.mean(axis=0) - edge.mean(axis=0), normal))
        shift = float(np.clip(shift, -max_vertex_shift, max_vertex_shift))
        shifted = edge + shift * normal[None, :]
        proposals[i].append(shifted[0])
        proposals[(i + 1) % len(coords)].append(shifted[1])
        edge_shifts.append(abs(shift))
        used_ids.add(match["matched_roofline_id"])

    refined_coords = []
    for original, vertex_proposals in zip(coords, proposals):
        refined = np.mean(vertex_proposals, axis=0) if vertex_proposals else original
        delta = refined - original
        norm = float(np.linalg.norm(delta))
        if norm > max_vertex_shift:
            refined = original + delta * (max_vertex_shift / norm)
        refined_coords.append(refined.tolist())
    polygon = Polygon(refined_coords)
    warnings = []
    fallback_used = False
    if not polygon.is_valid and fix_invalid:
        warnings.append("refined polygon invalid; attempting buffer(0)")
        polygon = _largest_polygon(polygon.buffer(0))
    if polygon is None or not polygon.is_valid or (preserve_topology and polygon.area <= 0):
        warnings.append("refinement fallback to mask polygon")
        polygon = mask_polygon
        fallback_used = True
    report = {
        "num_edges_total": len(edge_matches),
        "num_edges_refined": sum(1 for m in edge_matches if m.get("accepted")),
        "num_edges_preserved": sum(1 for m in edge_matches if not m.get("accepted")),
        "used_roofline_ids": sorted(used_ids),
        "max_shift": max(edge_shifts, default=0.0),
        "mean_shift": float(np.mean(edge_shifts)) if edge_shifts else 0.0,
        "area_before": float(mask_polygon.area),
        "area_after": float(polygon.area),
        "area_change_ratio": abs(float(polygon.area - mask_polygon.area)) / max(float(mask_polygon.area), 1e-6),
        "fallback_used": fallback_used,
        "warnings": warnings,
    }
    return polygon, report
