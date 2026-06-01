import json
from pathlib import Path

from shapely.geometry import mapping


def _feature(geometry, properties):
    return {"type": "Feature", "geometry": mapping(geometry), "properties": properties}


def write_features(path, features):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"type": "FeatureCollection", "features": features}, handle, ensure_ascii=False, indent=2)


def polygon_feature(polygon, instance_id, source, properties=None):
    props = {"instance_id": instance_id, "source": source, "coordinate_type": "dom_pixel"}
    props.update(properties or {})
    return _feature(polygon, props)


def roofline_features(rooflines, instance_id):
    from shapely.geometry import LineString

    features = []
    for line in rooflines:
        props = {"instance_id": instance_id, "source": line.get("candidate_role"), "coordinate_type": "dom_pixel"}
        props.update({k: v for k, v in line.items() if k != "points"})
        features.append(_feature(LineString(line["points"]), props))
    return features


def match_features(matches, instance_id):
    from shapely.geometry import LineString

    return [
        _feature(
            LineString(match["edge_points"]),
            {
                "instance_id": instance_id,
                "source": "matched_edges" if match["accepted"] else "unmatched_edges",
                "coordinate_type": "dom_pixel",
                **{k: v for k, v in match.items() if k not in {"edge_points", "roofline_points"}},
            },
        )
        for match in matches
    ]


def line_features(lines, instance_id, source):
    from shapely.geometry import LineString

    features = []
    for line in lines:
        props = {"instance_id": instance_id, "source": source, "coordinate_type": "dom_pixel"}
        props.update({key: value for key, value in line.items() if key not in {"points", "support_line"}})
        features.append(_feature(LineString(line["points"]), props))
    return features
