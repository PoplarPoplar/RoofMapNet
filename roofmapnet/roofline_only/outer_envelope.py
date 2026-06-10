def _candidate_points(candidates):
    points = []
    for candidate in candidates:
        p1, p2 = candidate["points"]
        points.extend([p1, p2, [(p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0]])
    return points


def _largest_polygon(geometry):
    if geometry.is_empty:
        return None
    if geometry.geom_type == "Polygon":
        return geometry
    polygons = [g for g in getattr(geometry, "geoms", []) if g.geom_type == "Polygon"]
    return max(polygons, key=lambda g: g.area) if polygons else None


def estimate_outer_envelope_from_rooflines(
    candidates,
    method="buffer_union",
    buffer_radius=8.0,
    min_area=100.0,
    use_outer_likelihood=True,
):
    try:
        from shapely.geometry import LineString, MultiPoint
        from shapely.ops import unary_union
    except ImportError as exc:
        raise RuntimeError("Shapely is required for outer envelope estimation.") from exc

    warnings = []
    used = []
    if use_outer_likelihood:
        used = [c for c in candidates if float(c.get("outer_boundary_likelihood", 0.0)) >= 0.62]
    if len(used) < 3:
        warnings.append("too few high-likelihood lines; using high-score long-line fallback")
        ranked = sorted(
            candidates,
            key=lambda c: float(c.get("score", 0.0)) * max(float(c.get("length", 0.0)), 1.0),
            reverse=True,
        )
        used = ranked[: max(3, min(len(ranked), max(10, len(ranked) // 4)))]

    envelope = None
    fallback_used = False
    method_used = method
    if method == "buffer_union" and used:
        try:
            buffered = [LineString(c["points"]).buffer(float(buffer_radius)) for c in used]
            union = unary_union(buffered)
            envelope = _largest_polygon(union)
            union_polygons = [union] if union.geom_type == "Polygon" else [
                g for g in getattr(union, "geoms", []) if g.geom_type == "Polygon"
            ]
            hull = MultiPoint(_candidate_points(used)).convex_hull
            if (
                len(union_polygons) > 1
                and hull.geom_type == "Polygon"
                and envelope is not None
                and envelope.area < 0.50 * hull.area
            ):
                warnings.append("buffer union is fragmented; using convex hull fallback")
                envelope = None
            if envelope is not None and envelope.area < min_area:
                warnings.append("buffer union envelope below minimum area")
                envelope = None
        except Exception as exc:  # Shapely can fail on malformed experimental geometry.
            warnings.append(f"buffer union failed: {exc}")
            envelope = None
    elif method != "buffer_union":
        warnings.append(f"unsupported envelope method: {method}")

    if envelope is None:
        fallback_used = True
        method_used = "convex_hull_fallback"
        points = _candidate_points(used or candidates)
        envelope = MultiPoint(points).convex_hull if points else None
        if envelope is not None and envelope.geom_type != "Polygon":
            warnings.append("convex hull fallback did not produce a polygon")
            envelope = None

    report = {
        "method_used": method_used,
        "buffer_radius": float(buffer_radius),
        "num_input_lines": len(candidates),
        "num_used_lines": len(used),
        "envelope_area": float(envelope.area) if envelope is not None else 0.0,
        "envelope_bbox": list(map(float, envelope.bounds)) if envelope is not None else None,
        "fallback_used": bool(fallback_used),
        "warnings": warnings,
    }
    return envelope, report
