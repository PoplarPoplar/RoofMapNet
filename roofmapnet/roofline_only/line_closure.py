import math

import numpy as np

from roofmapnet.roofline_only.line_geometry import (
    angle_diff_deg,
    endpoint_direction,
    infinite_line_intersection,
    line_angle_deg,
    line_length,
    line_points,
)
from roofmapnet.roofline_only.line_graph import build_line_graph
from roofmapnet.roofline_only.line_merge import merge_collinear_segments


def _node_edges(graph):
    out = {n["node_id"]: [] for n in graph["nodes"]}
    for e in graph["edges"]:
        out[e["node_start"]].append(e)
        out[e["node_end"]].append(e)
    return out


def _open_endpoint_line(open_node, node_edges):
    edges = node_edges.get(open_node["node_id"], [])
    if not edges:
        return None
    edge = edges[0]
    return {"points": edge["points"], "score": edge.get("score", 0.0), "line_id": edge.get("edge_id")}


def _direction_compatible(line_a, endpoint_a, line_b, endpoint_b, max_angle_diff):
    da = endpoint_direction(line_a, endpoint_a)
    db = endpoint_direction(line_b, endpoint_b)
    angle = math.degrees(math.acos(float(np.clip(np.dot(da, -db), -1.0, 1.0))))
    return angle <= max_angle_diff or angle >= 180.0 - max_angle_diff


def _bridge_open_endpoints(graph, bridge_gap, max_bridge_angle_diff):
    node_edges = _node_edges(graph)
    open_nodes = list(graph["open_endpoints"])
    used = set()
    bridges = []
    for i, a in enumerate(open_nodes):
        if a["node_id"] in used:
            continue
        best = None
        p_a = np.asarray(a["point"], dtype=float)
        line_a = _open_endpoint_line(a, node_edges)
        for b in open_nodes[i + 1 :]:
            if b["node_id"] in used:
                continue
            p_b = np.asarray(b["point"], dtype=float)
            dist = float(np.linalg.norm(p_a - p_b))
            if dist > bridge_gap:
                continue
            line_b = _open_endpoint_line(b, node_edges)
            if line_a and line_b and not _direction_compatible(line_a, tuple(p_a), line_b, tuple(p_b), max_bridge_angle_diff):
                continue
            if best is None or dist < best[0]:
                best = (dist, b)
        if best is None:
            continue
        _, b = best
        used.add(a["node_id"])
        used.add(b["node_id"])
        points = [list(map(float, a["point"])), list(map(float, b["point"]))]
        bridges.append(
            {
                "line_id": f"closure_bridge_{len(bridges):04d}",
                "edge_id": f"closure_bridge_{len(bridges):04d}",
                "points": points,
                "score": 0.0,
                "length": line_length(points),
                "angle_deg": line_angle_deg(points),
                "generated_by": "closure_bridge",
            }
        )
    return bridges


def _extension_edges(graph, max_extend_dist):
    node_edges = _node_edges(graph)
    open_nodes = list(graph["open_endpoints"])
    extensions = []
    used = set()
    for i, a in enumerate(open_nodes):
        if a["node_id"] in used:
            continue
        line_a = _open_endpoint_line(a, node_edges)
        if line_a is None:
            continue
        p_a = tuple(a["point"])
        best = None
        for b in open_nodes[i + 1 :]:
            if b["node_id"] in used:
                continue
            line_b = _open_endpoint_line(b, node_edges)
            if line_b is None:
                continue
            if angle_diff_deg(line_angle_deg(line_a), line_angle_deg(line_b)) < 15.0:
                continue
            inter = infinite_line_intersection(line_a, line_b)
            if inter is None:
                continue
            da = math.hypot(inter[0] - p_a[0], inter[1] - p_a[1])
            db = math.hypot(inter[0] - b["point"][0], inter[1] - b["point"][1])
            if da <= max_extend_dist and db <= max_extend_dist:
                cost = da + db
                if best is None or cost < best[0]:
                    best = (cost, b, inter, da, db)
        if best is None:
            continue
        _, b, inter, da, db = best
        used.add(a["node_id"])
        used.add(b["node_id"])
        for node, dist in ((a, da), (b, db)):
            if dist <= 1e-6:
                continue
            points = [list(map(float, node["point"])), [float(inter[0]), float(inter[1])]]
            extensions.append(
                {
                    "line_id": f"extension_intersection_{len(extensions):04d}",
                    "edge_id": f"extension_intersection_{len(extensions):04d}",
                    "points": points,
                    "score": 0.0,
                    "length": line_length(points),
                    "angle_deg": line_angle_deg(points),
                    "generated_by": "extension_intersection",
                }
            )
    return extensions


def _prune_short_dangles(lines, graph, min_dangle_length):
    dangling_ids = {e["source_line_id"] for e in graph["edges"] if e.get("dangling") and e.get("length", 0.0) < min_dangle_length and e.get("score", 0.0) < 0.75}
    if not dangling_ids:
        return lines, 0
    pruned = []
    count = 0
    for line in lines:
        if line.get("line_id") in dangling_ids:
            count += 1
            continue
        pruned.append(line)
    return pruned, count


def close_roofline_graph(
    candidates,
    snap_dist: float = 8.0,
    bridge_gap: float = 15.0,
    max_bridge_angle_diff: float = 35.0,
    extend_to_intersection: bool = True,
    max_extend_dist: float = 20.0,
    prune_dangle: bool = True,
    min_dangle_length: float = 10.0,
    max_bridge_edges_ratio: float = 0.35,
):
    merged, merge_report = merge_collinear_segments(candidates)
    graph_before = build_line_graph(merged, snap_dist=snap_dist)
    closure_edges = _bridge_open_endpoints(graph_before, bridge_gap, max_bridge_angle_diff)
    lines_with_closure = merged + closure_edges
    graph_after_bridge = build_line_graph(lines_with_closure, snap_dist=snap_dist)

    extension_edges = []
    if extend_to_intersection:
        extension_edges = _extension_edges(graph_after_bridge, max_extend_dist)
        closure_edges.extend(extension_edges)
        lines_with_closure = merged + closure_edges

    graph_after_extension = build_line_graph(lines_with_closure, snap_dist=snap_dist)
    pruned_count = 0
    if prune_dangle:
        lines_with_closure, pruned_count = _prune_short_dangles(lines_with_closure, graph_after_extension, min_dangle_length)
    graph_final = build_line_graph(lines_with_closure, snap_dist=snap_dist)

    total_roofline_length = float(sum(l.get("length", line_length(l)) for l in merged))
    total_bridge_length = float(sum(e.get("length", line_length(e)) for e in closure_edges))
    bridge_ratio = total_bridge_length / total_roofline_length if total_roofline_length > 0 else 0.0
    warnings = []
    if bridge_ratio > max_bridge_edges_ratio:
        warnings.append("closure relies too much on generated bridges")
    if graph_final["graph_report"]["num_open_endpoints"] > 0:
        warnings.append("open endpoints remain after closure")

    closure_report = {
        "num_input_lines": len(candidates),
        "num_after_merge": len(merged),
        "num_nodes": graph_final["graph_report"]["num_nodes"],
        "num_edges_before_closure": graph_before["graph_report"]["num_edges"],
        "num_open_endpoints_before": graph_before["graph_report"]["num_open_endpoints"],
        "num_bridge_edges_added": sum(1 for e in closure_edges if e["generated_by"] == "closure_bridge"),
        "num_extension_edges_added": sum(1 for e in closure_edges if e["generated_by"] == "extension_intersection"),
        "num_open_endpoints_after": graph_final["graph_report"]["num_open_endpoints"],
        "num_dangling_edges_pruned": pruned_count,
        "total_roofline_length": total_roofline_length,
        "total_bridge_length": total_bridge_length,
        "bridge_length_ratio": bridge_ratio,
        "warnings": warnings,
    }
    return {
        "merged_lines": merged,
        "closed_lines": lines_with_closure,
        "closure_edges": closure_edges,
        "graph_nodes": graph_final["nodes"],
        "graph_edges": graph_final["edges"],
        "merge_report": merge_report,
        "closure_report": closure_report,
    }

