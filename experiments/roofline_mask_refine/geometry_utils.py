import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


def as_point(p: Sequence[float]) -> Point:
    return (float(p[0]), float(p[1]))


def close_ring(points: Sequence[Sequence[float]]) -> List[Point]:
    pts = [as_point(p) for p in points]
    if pts and pts[0] != pts[-1]:
        pts.append(pts[0])
    return pts


def open_ring(points: Sequence[Sequence[float]]) -> List[Point]:
    pts = [as_point(p) for p in points]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return pts


def edges(points: Sequence[Sequence[float]]):
    pts = open_ring(points)
    return [(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]


def ring_area(points: Sequence[Sequence[float]]) -> float:
    pts = close_ring(points)
    area = 0.0
    for p, q in zip(pts[:-1], pts[1:]):
        area += p[0] * q[1] - q[0] * p[1]
    return 0.5 * area


def polygon_area(points: Sequence[Sequence[float]]) -> float:
    return abs(ring_area(points))


def ensure_ccw(points: Sequence[Sequence[float]]) -> List[Point]:
    pts = open_ring(points)
    if ring_area(pts) < 0:
        pts.reverse()
    return pts


def length(line) -> float:
    p, q = as_point(line[0]), as_point(line[1])
    return float(math.hypot(q[0] - p[0], q[1] - p[1]))


def unit_direction(line) -> np.ndarray:
    p, q = np.asarray(line[0], dtype=float), np.asarray(line[1], dtype=float)
    v = q - p
    n = float(np.linalg.norm(v))
    if n <= 1e-9:
        return np.array([1.0, 0.0], dtype=float)
    return v / n


def unit_normal(line) -> np.ndarray:
    d = unit_direction(line)
    return np.array([-d[1], d[0]], dtype=float)


def angle_deg(line) -> float:
    p, q = as_point(line[0]), as_point(line[1])
    return math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) % 180.0


def angle_diff_deg(a: float, b: float) -> float:
    d = abs((float(a) % 180.0) - (float(b) % 180.0)) % 180.0
    return min(d, 180.0 - d)


def signed_distance_to_line(point: Sequence[float], line) -> float:
    p0 = np.asarray(line[0], dtype=float)
    n = unit_normal(line)
    return float(np.dot(np.asarray(point, dtype=float) - p0, n))


def normal_distance(line_a, line_b) -> float:
    vals = [signed_distance_to_line(line_b[0], line_a), signed_distance_to_line(line_b[1], line_a)]
    return float(abs(sum(vals) * 0.5))


def projection_interval(line, origin=None, direction=None):
    if origin is None:
        origin = line[0]
    if direction is None:
        direction = unit_direction(line)
    o = np.asarray(origin, dtype=float)
    d = np.asarray(direction, dtype=float)
    vals = [float(np.dot(np.asarray(p, dtype=float) - o, d)) for p in line]
    return (min(vals), max(vals))


def interval_overlap(a, b) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def interval_gap(a, b) -> float:
    if a[1] < b[0]:
        return float(b[0] - a[1])
    if b[1] < a[0]:
        return float(a[0] - b[1])
    return 0.0


def projection_metrics(edge, line):
    d = unit_direction(edge)
    edge_i = projection_interval(edge, origin=edge[0], direction=d)
    line_i = projection_interval(line, origin=edge[0], direction=d)
    overlap = interval_overlap(edge_i, line_i)
    edge_len = max(edge_i[1] - edge_i[0], 1e-9)
    return float(overlap / edge_len), float(interval_gap(edge_i, line_i))


def infinite_line_intersection(line_a, line_b, eps: float = 1e-9) -> Optional[Point]:
    x1, y1 = as_point(line_a[0])
    x2, y2 = as_point(line_a[1])
    x3, y3 = as_point(line_b[0])
    x4, y4 = as_point(line_b[1])
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < eps:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return (float(px), float(py))


def point_distance(a, b) -> float:
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def max_vertex_shift(a, b) -> float:
    pa, pb = open_ring(a), open_ring(b)
    if len(pa) != len(pb):
        return float("inf")
    return max((point_distance(x, y) for x, y in zip(pa, pb)), default=0.0)


def min_edge_length(points) -> float:
    return min((length(e) for e in edges(points)), default=0.0)


def min_turn_angle(points) -> float:
    pts = open_ring(points)
    if len(pts) < 3:
        return 0.0
    vals = []
    for i, p in enumerate(pts):
        prev = np.asarray(pts[i - 1], dtype=float) - np.asarray(p, dtype=float)
        nxt = np.asarray(pts[(i + 1) % len(pts)], dtype=float) - np.asarray(p, dtype=float)
        npv, nnv = np.linalg.norm(prev), np.linalg.norm(nxt)
        if npv <= 1e-9 or nnv <= 1e-9:
            vals.append(0.0)
            continue
        c = float(np.clip(np.dot(prev, nxt) / (npv * nnv), -1.0, 1.0))
        vals.append(math.degrees(math.acos(c)))
    return min(vals)


def segments_intersect(a, b, c, d, eps=1e-9) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def on_seg(p, q, r):
        return min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps

    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    if abs(o1) < eps and on_seg(a, c, b):
        return True
    if abs(o2) < eps and on_seg(a, d, b):
        return True
    if abs(o3) < eps and on_seg(c, a, d):
        return True
    if abs(o4) < eps and on_seg(c, b, d):
        return True
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def is_simple_polygon(points) -> bool:
    es = edges(points)
    n = len(es)
    if n < 3:
        return False
    for i, (a, b) in enumerate(es):
        for j, (c, d) in enumerate(es):
            if j <= i:
                continue
            if (j == i + 1) or (i == 0 and j == n - 1):
                continue
            if segments_intersect(a, b, c, d):
                return False
    return True


def clip_polygon(subject, clip):
    # Sutherland-Hodgman，要求 clip 为 CCW 凸多边形；本实验主要用于保守 IoU 诊断。
    output = open_ring(subject)
    cp = ensure_ccw(clip)
    for i in range(len(cp)):
        a, b = cp[i], cp[(i + 1) % len(cp)]
        inp = output
        output = []
        if not inp:
            break

        def inside(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-7

        for s, e in zip(inp, inp[1:] + inp[:1]):
            if inside(e):
                if not inside(s):
                    hit = infinite_line_intersection((s, e), (a, b))
                    if hit is not None:
                        output.append(hit)
                output.append(e)
            elif inside(s):
                hit = infinite_line_intersection((s, e), (a, b))
                if hit is not None:
                    output.append(hit)
    return output


def polygon_iou(a, b) -> float:
    pa, pb = open_ring(a), open_ring(b)
    if len(pa) == len(pb) and all(point_distance(x, y) <= 1e-7 for x, y in zip(pa, pb)):
        return 1.0
    area_a, area_b = polygon_area(a), polygon_area(b)
    if area_a <= 1e-9 or area_b <= 1e-9:
        return 0.0
    # base roofprint 可能是非凸多边形。无 shapely 环境下用稳定的网格采样估算 IoU，
    # validation 只需要作为安全阈值诊断，不参与生成精确顶点。
    minx = min(min(p[0] for p in pa), min(p[0] for p in pb))
    maxx = max(max(p[0] for p in pa), max(p[0] for p in pb))
    miny = min(min(p[1] for p in pa), min(p[1] for p in pb))
    maxy = max(max(p[1] for p in pa), max(p[1] for p in pb))
    width = max(maxx - minx, 1e-9)
    height = max(maxy - miny, 1e-9)
    cells = 220
    nx = max(32, min(cells, int(round(cells * width / max(width, height)))))
    ny = max(32, min(cells, int(round(cells * height / max(width, height)))))
    inter = 0
    union = 0
    for iy in range(ny):
        y = miny + (iy + 0.5) * height / ny
        for ix in range(nx):
            x = minx + (ix + 0.5) * width / nx
            ina = point_in_polygon((x, y), pa)
            inb = point_in_polygon((x, y), pb)
            if ina or inb:
                union += 1
                if ina and inb:
                    inter += 1
    return float(inter / union) if union else 0.0


def point_in_polygon(point, polygon) -> bool:
    x, y = point
    pts = open_ring(polygon)
    inside = False
    j = len(pts) - 1
    for i, pi in enumerate(pts):
        pj = pts[j]
        if ((pi[1] > y) != (pj[1] > y)) and (
            x < (pj[0] - pi[0]) * (y - pi[1]) / ((pj[1] - pi[1]) or 1e-12) + pi[0]
        ):
            inside = not inside
        j = i
    return inside


def sample_boundary(points, step: float = 5.0) -> List[Point]:
    samples = []
    for p, q in edges(points):
        seg_len = length((p, q))
        count = max(1, int(math.ceil(seg_len / max(step, 1e-6))))
        for k in range(count):
            t = k / count
            samples.append((p[0] * (1 - t) + q[0] * t, p[1] * (1 - t) + q[1] * t))
    return samples


def point_segment_distance(point, line) -> float:
    p = np.asarray(point, dtype=float)
    a = np.asarray(line[0], dtype=float)
    b = np.asarray(line[1], dtype=float)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def hausdorff_distance(a, b) -> float:
    sa, sb = sample_boundary(a), sample_boundary(b)
    if not sa or not sb:
        return float("inf")
    ea, eb = edges(a), edges(b)
    da = max(min(point_segment_distance(p, e) for e in eb) for p in sa)
    db = max(min(point_segment_distance(p, e) for e in ea) for p in sb)
    return float(max(da, db))


def transform_world_to_pixel(points, align):
    min_x, _, _ = align["min_point"]
    _, max_y, _ = align["max_point"]
    rate = float(align["rate"])
    return [(float((x - min_x) / rate), float((max_y - y) / rate)) for x, y in open_ring(points)]


def transform_pixel_to_world(points, align):
    min_x, _, _ = align["min_point"]
    _, max_y, _ = align["max_point"]
    rate = float(align["rate"])
    return [(float(min_x + x * rate), float(max_y - y * rate)) for x, y in open_ring(points)]


def bbox(points):
    pts = open_ring(points)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)
