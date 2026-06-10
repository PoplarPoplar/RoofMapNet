from collections import defaultdict

import numpy as np

from roofmapnet.roofline_only.line_geometry import (
    angle_diff_deg,
    interval_gap,
    line_length,
    line_normal_offset,
    line_points,
    merge_line_endpoints,
    normal_vector,
    projection_interval,
)


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _compatible(a, b, angle_thresh, line_dist_thresh, gap_thresh):
    if angle_diff_deg(a.get("angle_deg", 0.0), b.get("angle_deg", 0.0)) > angle_thresh:
        return False
    p1, _ = line_points(a)
    n = normal_vector(a)
    dist = abs(line_normal_offset(b, p1, n))
    if dist > line_dist_thresh:
        return False
    d = np.array([n[1], -n[0]], dtype=float)
    ia = projection_interval(a, origin=p1, direction=d)
    ib = projection_interval(b, origin=p1, direction=d)
    return interval_gap(ia, ib) <= gap_thresh


def merge_collinear_segments(
    candidates,
    angle_thresh: float = 10.0,
    line_dist_thresh: float = 5.0,
    gap_thresh: float = 12.0,
):
    items = [dict(c) for c in candidates]
    n = len(items)
    if n == 0:
        return [], {"num_input": 0, "num_output": 0, "num_merged_groups": 0}

    uf = _UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            if _compatible(items[i], items[j], angle_thresh, line_dist_thresh, gap_thresh):
                uf.union(i, j)

    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(items[i])

    merged = []
    merged_groups = 0
    for group_idx, group in enumerate(groups.values()):
        if len(group) > 1:
            merged_groups += 1
        points = merge_line_endpoints(group)
        lengths = np.asarray([max(g.get("length", line_length(g)), 1e-6) for g in group], dtype=float)
        scores = np.asarray([g.get("score", 0.0) for g in group], dtype=float)
        score = float(np.average(scores, weights=lengths)) if len(group) else 0.0
        base = dict(group[0])
        base.update(
            {
                "line_id": f"merged_{group_idx:04d}",
                "points": points,
                "score": max(float(score), max(float(g.get("score", 0.0)) for g in group)),
                "length": line_length(points),
                "angle_deg": float(group[0].get("angle_deg", 0.0)),
                "merged_from": [g.get("line_id", str(i)) for i, g in enumerate(group)],
                "generated_by": "roofmapnet",
            }
        )
        merged.append(base)

    merge_report = {
        "num_input": n,
        "num_output": len(merged),
        "num_merged_groups": merged_groups,
    }
    return merged, merge_report

