from .geometry_utils import edges, infinite_line_intersection, max_vertex_shift, open_ring


def build_polygon_from_supports(base_polygon_px, supports, config):
    base_edges = edges(base_polygon_px)
    working = [dict(s) for s in supports]
    warnings = []

    def attempt(curr):
        lines = [item["support_line"] for item in curr]
        pts = []
        for i in range(len(lines)):
            prev_line = lines[i - 1]
            line = lines[i]
            hit = infinite_line_intersection(prev_line, line)
            if hit is None:
                return None, i
            pts.append(hit)
        return pts, None

    polygon, failed_at = attempt(working)
    if polygon is None:
        # 相邻支撑线平行时，先把相关边回退到原 regularized edge，再求交。
        for idx in {failed_at, (failed_at - 1) % len(working)}:
            working[idx]["source"] = "regularized"
            working[idx]["support_line"] = base_edges[idx]
            working[idx]["reject_reason"] = "parallel_intersection_rollback"
        warnings.append(f"parallel support lines near vertex {failed_at}; rolled back adjacent edges")
        polygon, failed_at = attempt(working)

    if polygon is None:
        warnings.append(f"support line intersection failed at vertex {failed_at}; global fallback")
        return open_ring(base_polygon_px), working, {"success": False, "warnings": warnings, "used_global_fallback": True}

    shift = max_vertex_shift(base_polygon_px, polygon)
    return polygon, working, {"success": True, "warnings": warnings, "used_global_fallback": False, "max_vertex_shift_px": float(shift)}
