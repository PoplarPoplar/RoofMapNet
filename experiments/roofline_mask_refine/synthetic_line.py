from .geometry_utils import edges, signed_distance_to_line


def build_synthetic_supports(base_polygon_px, edge_matches, config, boundary_points=None):
    base_edges = edges(base_polygon_px)
    supports = []
    for match, base_edge in zip(edge_matches, base_edges):
        if match["source"] == "roofline":
            supports.append(match)
            continue

        support = [base_edge[0], base_edge[1]]
        shift = 0.0
        source = "synthetic"
        # 预留 mask boundary 校正接口：固定 base edge 方向，只允许沿法线小幅平移。
        if boundary_points:
            nearby = []
            for p in boundary_points:
                d = signed_distance_to_line(p, base_edge)
                if abs(d) <= config.max_synthetic_shift_px:
                    nearby.append(d)
            if nearby:
                nearby.sort()
                shift = float(nearby[len(nearby) // 2])
                n = (
                    -(base_edge[1][1] - base_edge[0][1]),
                    base_edge[1][0] - base_edge[0][0],
                )
                norm = (n[0] ** 2 + n[1] ** 2) ** 0.5 or 1.0
                nx, ny = n[0] / norm, n[1] / norm
                support = [(base_edge[0][0] + nx * shift, base_edge[0][1] + ny * shift), (base_edge[1][0] + nx * shift, base_edge[1][1] + ny * shift)]
                source = "synthetic_boundary_median"

        supports.append(
            {
                **match,
                "source": source,
                "support_line": support,
                "matched_roofline_index": None,
                "synthetic_shift_px": float(shift),
                "reject_reason": match.get("reject_reason"),
            }
        )
    return supports
