from roofmapnet.roofline_only.line_geometry import line_length


def polygonize_closed_rooflines(closed_lines, min_polygon_area: float = 100.0, top_k: int = 5):
    try:
        from shapely.geometry import LineString
        from shapely.ops import polygonize, unary_union
    except ImportError as exc:
        raise RuntimeError("Shapely is required for roofline-only polygonize. Install shapely in the RoofMapNet environment.") from exc

    line_strings = []
    for line in closed_lines:
        if line_length(line) <= 0:
            continue
        line_strings.append(LineString(line["points"]))

    report = {
        "num_input_lines": len(closed_lines),
        "num_lines_for_polygonize": len(line_strings),
        "min_polygon_area": float(min_polygon_area),
        "top_k": int(top_k),
        "failure_reason": "",
    }
    if not line_strings:
        report["failure_reason"] = "no lines for polygonize"
        return [], report

    merged = unary_union(line_strings)
    polygons = []
    for idx, poly in enumerate(polygonize(merged)):
        if not poly.is_valid:
            continue
        if poly.area < min_polygon_area:
            continue
        polygons.append(
            {
                "polygon_id": f"poly_{idx:04d}",
                "geometry": poly,
                "area": float(poly.area),
                "bbox": list(map(float, poly.bounds)),
                "valid": bool(poly.is_valid),
                "is_hole_or_inner_loop": False,
            }
        )
    polygons.sort(key=lambda p: p["area"], reverse=True)
    for i, candidate in enumerate(polygons):
        candidate["is_hole_or_inner_loop"] = any(
            other["geometry"].contains(candidate["geometry"].representative_point())
            for j, other in enumerate(polygons)
            if i != j and other["area"] > candidate["area"]
        )
    report["num_polygon_candidates"] = len(polygons)
    if not polygons:
        report["failure_reason"] = "polygonize produced no polygon"
    return polygons, report
