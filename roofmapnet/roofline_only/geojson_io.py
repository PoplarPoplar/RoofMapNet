import json
from pathlib import Path


def _line_feature(points, properties):
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": points}, "properties": properties}


def _point_feature(point, properties):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": point}, "properties": properties}


def _polygon_feature(polygon, properties):
    try:
        from shapely.geometry import mapping
    except ImportError as exc:
        raise RuntimeError("Shapely is required to export polygon GeoJSON.") from exc
    return {"type": "Feature", "geometry": mapping(polygon), "properties": properties}


def write_feature_collection(path, features):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"type": "FeatureCollection", "features": features}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def candidate_features(candidates, instance_id, source_override=None):
    features = []
    for c in candidates:
        props = {
            "instance_id": instance_id,
            "source": source_override or c.get("candidate_role", "roofmapnet_candidate_raw"),
            "coordinate_type": "dom_pixel",
            "line_id": c.get("line_id"),
            "score": c.get("score"),
            "outer_boundary_likelihood": c.get("outer_boundary_likelihood"),
            "length": c.get("length"),
            "generated_by": c.get("generated_by", "roofmapnet"),
            "warning": c.get("warning", ""),
            "candidate_role": c.get("candidate_role"),
        }
        features.append(_line_feature(c["points"], props))
    return features


def graph_features(nodes, edges, instance_id):
    features = []
    for e in edges:
        features.append(
            _line_feature(
                e["points"],
                {
                    "instance_id": instance_id,
                    "source": "closed_roofline_graph",
                    "coordinate_type": "dom_pixel",
                    "edge_id": e.get("edge_id"),
                    "line_id": e.get("source_line_id"),
                    "score": e.get("score"),
                    "length": e.get("length"),
                    "generated_by": e.get("generated_by"),
                    "warning": "dangling" if e.get("dangling") else "",
                },
            )
        )
    for n in nodes:
        features.append(
            _point_feature(
                n["point"],
                {
                    "instance_id": instance_id,
                    "source": "graph_node",
                    "coordinate_type": "dom_pixel",
                    "node_id": n.get("node_id"),
                    "degree": n.get("degree"),
                },
            )
        )
    return features


def line_features(lines, instance_id, source):
    features = []
    for line in lines:
        features.append(
            _line_feature(
                line["points"],
                {
                    "instance_id": instance_id,
                    "source": line.get("generated_by", source) if source in {"closure_bridge", "extension_intersection"} else source,
                    "coordinate_type": "dom_pixel",
                    "line_id": line.get("line_id"),
                    "edge_id": line.get("edge_id"),
                    "score": line.get("score"),
                    "outer_boundary_likelihood": line.get("outer_boundary_likelihood"),
                    "length": line.get("length"),
                    "generated_by": line.get("generated_by", "roofmapnet"),
                    "warning": line.get("warning", ""),
                },
            )
        )
    return features


def polygon_features(polygons, instance_id, source, include_score=True):
    features = []
    for p in polygons:
        props = {
            "instance_id": instance_id,
            "source": source,
            "coordinate_type": "dom_pixel",
            "polygon_id": p.get("polygon_id"),
            "score": p.get("score") if include_score else None,
            "area": p.get("area"),
            "bbox": p.get("bbox"),
            "bbox_area": p.get("bbox_area"),
            "roofline_support_ratio": p.get("roofline_support_ratio"),
            "closure_bridge_length_ratio": p.get("closure_bridge_length_ratio"),
            "area_ratio_to_envelope": p.get("area_ratio_to_envelope"),
            "bbox_coverage_ratio_to_envelope": p.get("bbox_coverage_ratio_to_envelope"),
            "contains_candidate_points_ratio": p.get("contains_candidate_points_ratio"),
            "endpoint_coverage_ratio": p.get("endpoint_coverage_ratio"),
            "is_local_loop": p.get("is_local_loop"),
            "is_hole_or_inner_loop": p.get("is_hole_or_inner_loop"),
            "selected": p.get("selected", False),
            "rejected_reason": p.get("rejected_reason", ""),
            "generated_by": "roofline_only",
            "warning": p.get("warning", ""),
        }
        features.append(_polygon_feature(p["geometry"], props))
    return features
