import math

import numpy as np

from roofmapnet.roofline_only.line_geometry import line_length, line_points


def _cluster_endpoints(endpoints, snap_dist):
    clusters = []
    assignments = []
    for p in endpoints:
        p_arr = np.asarray(p, dtype=float)
        best_idx = None
        best_dist = float("inf")
        for i, cluster in enumerate(clusters):
            dist = float(np.linalg.norm(p_arr - cluster["center"]))
            if dist < best_dist:
                best_idx, best_dist = i, dist
        if best_idx is not None and best_dist <= snap_dist:
            cluster = clusters[best_idx]
            cluster["points"].append(p_arr)
            cluster["center"] = np.mean(cluster["points"], axis=0)
            assignments.append(best_idx)
        else:
            clusters.append({"points": [p_arr], "center": p_arr.copy()})
            assignments.append(len(clusters) - 1)
    return clusters, assignments


def build_line_graph(lines, snap_dist: float = 8.0):
    endpoints = []
    for line in lines:
        p1, p2 = line_points(line)
        endpoints.extend([p1, p2])
    clusters, assignments = _cluster_endpoints(endpoints, snap_dist)
    nodes = []
    for i, c in enumerate(clusters):
        nodes.append({"node_id": f"node_{i:04d}", "point": c["center"].astype(float).tolist(), "degree": 0})

    edges = []
    for i, line in enumerate(lines):
        n1 = assignments[2 * i]
        n2 = assignments[2 * i + 1]
        if n1 == n2:
            continue
        p1 = nodes[n1]["point"]
        p2 = nodes[n2]["point"]
        length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        edge = {
            "edge_id": f"edge_{len(edges):04d}",
            "source_line_id": line.get("line_id", line.get("edge_id", str(i))),
            "node_start": nodes[n1]["node_id"],
            "node_end": nodes[n2]["node_id"],
            "points": [p1, p2],
            "score": float(line.get("score", 0.0)),
            "length": float(line.get("length", length)),
            "snapped_length": float(length),
            "generated_by": line.get("generated_by", "roofmapnet"),
            "merged_from": line.get("merged_from"),
        }
        edges.append(edge)
        nodes[n1]["degree"] += 1
        nodes[n2]["degree"] += 1

    node_by_id = {n["node_id"]: n for n in nodes}
    open_endpoints = [n for n in nodes if n["degree"] == 1]
    for edge in edges:
        edge["dangling"] = node_by_id[edge["node_start"]]["degree"] == 1 or node_by_id[edge["node_end"]]["degree"] == 1
        edge["length"] = line_length(edge["points"])

    graph_report = {
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "num_open_endpoints": len(open_endpoints),
        "num_dangling_edges": sum(1 for e in edges if e["dangling"]),
        "snap_dist": float(snap_dist),
    }
    return {
        "nodes": nodes,
        "edges": edges,
        "open_endpoints": open_endpoints,
        "graph_report": graph_report,
    }

