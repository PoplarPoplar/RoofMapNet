def regularize_roofprint(polygon, simplify_tolerance=1.5, min_edge_length=3.0):
    from shapely.geometry import Polygon

    simplified = polygon.simplify(float(simplify_tolerance), preserve_topology=True)
    coords = list(simplified.exterior.coords[:-1])
    if len(coords) < 4:
        return polygon
    kept = []
    for point in coords:
        if not kept:
            kept.append(point)
            continue
        dx, dy = point[0] - kept[-1][0], point[1] - kept[-1][1]
        if dx * dx + dy * dy >= min_edge_length * min_edge_length:
            kept.append(point)
    if len(kept) < 3:
        return simplified
    regularized = Polygon(kept)
    return regularized if regularized.is_valid and regularized.area > 0 else simplified
