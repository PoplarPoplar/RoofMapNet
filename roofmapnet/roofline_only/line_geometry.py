import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


def as_point(p: Sequence[float]) -> Point:
    return (float(p[0]), float(p[1]))


def line_points(line) -> Tuple[Point, Point]:
    pts = line.get("points", line) if isinstance(line, dict) else line
    return as_point(pts[0]), as_point(pts[1])


def line_length(points) -> float:
    p1, p2 = line_points(points)
    return float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))


def line_angle_deg(points) -> float:
    p1, p2 = line_points(points)
    angle = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
    return normalize_angle_180(angle)


def normalize_angle_180(angle: float) -> float:
    angle = float(angle) % 180.0
    return angle + 180.0 if angle < 0 else angle


def angle_diff_deg(a: float, b: float) -> float:
    d = abs(normalize_angle_180(a) - normalize_angle_180(b)) % 180.0
    return min(d, 180.0 - d)


def direction_vector(points) -> np.ndarray:
    p1, p2 = line_points(points)
    v = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        return np.array([1.0, 0.0], dtype=float)
    return v / n


def normal_vector(points) -> np.ndarray:
    v = direction_vector(points)
    return np.array([-v[1], v[0]], dtype=float)


def point_line_distance(point: Point, points) -> float:
    p = np.array(point, dtype=float)
    p1, p2 = line_points(points)
    a = np.array(p1, dtype=float)
    b = np.array(p2, dtype=float)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        return float(np.linalg.norm(p - a))
    t = float(np.dot(p - a, ab) / denom)
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def point_segment_distance(point: Point, points) -> float:
    p = np.array(point, dtype=float)
    p1, p2 = line_points(points)
    a = np.array(p1, dtype=float)
    b = np.array(p2, dtype=float)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def segment_distance(line_a, line_b) -> float:
    a1, a2 = line_points(line_a)
    b1, b2 = line_points(line_b)
    if segment_intersection(a1, a2, b1, b2) is not None:
        return 0.0
    return min(
        point_segment_distance(a1, (b1, b2)),
        point_segment_distance(a2, (b1, b2)),
        point_segment_distance(b1, (a1, a2)),
        point_segment_distance(b2, (a1, a2)),
    )


def projection_interval(points, origin: Optional[Point] = None, direction: Optional[np.ndarray] = None):
    p1, p2 = line_points(points)
    if origin is None:
        origin = p1
    if direction is None:
        direction = direction_vector(points)
    o = np.array(origin, dtype=float)
    d = np.array(direction, dtype=float)
    vals = [float(np.dot(np.array(p, dtype=float) - o, d)) for p in (p1, p2)]
    return min(vals), max(vals)


def interval_gap(a, b) -> float:
    if a[1] < b[0]:
        return float(b[0] - a[1])
    if b[1] < a[0]:
        return float(a[0] - b[1])
    return 0.0


def line_normal_offset(points, origin: Point, normal: np.ndarray) -> float:
    p1, p2 = line_points(points)
    o = np.array(origin, dtype=float)
    n = np.array(normal, dtype=float)
    return float((np.dot(np.array(p1) - o, n) + np.dot(np.array(p2) - o, n)) / 2.0)


def merge_line_endpoints(lines: Sequence[dict]) -> List[List[float]]:
    if not lines:
        return [[0.0, 0.0], [0.0, 0.0]]
    base = lines[0].get("points", lines[0])
    p0 = np.array(line_points(base)[0], dtype=float)
    d = direction_vector(base)
    pts = []
    for line in lines:
        p1, p2 = line_points(line)
        pts.extend([np.array(p1, dtype=float), np.array(p2, dtype=float)])
    projections = [float(np.dot(p - p0, d)) for p in pts]
    min_i = int(np.argmin(projections))
    max_i = int(np.argmax(projections))
    return [pts[min_i].tolist(), pts[max_i].tolist()]


def convex_hull(points: Iterable[Sequence[float]]) -> List[Point]:
    pts = sorted(set((float(p[0]), float(p[1])) for p in points))
    if len(pts) <= 1:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def distance_to_polyline(point: Point, polyline: Sequence[Point], closed: bool = False) -> float:
    if len(polyline) < 2:
        return float("inf")
    segments = list(zip(polyline[:-1], polyline[1:]))
    if closed:
        segments.append((polyline[-1], polyline[0]))
    return min(point_segment_distance(point, seg) for seg in segments)


def segment_intersection(p1: Point, p2: Point, p3: Point, p4: Point, eps: float = 1e-9) -> Optional[Point]:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < eps:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    if (
        min(x1, x2) - eps <= px <= max(x1, x2) + eps
        and min(y1, y2) - eps <= py <= max(y1, y2) + eps
        and min(x3, x4) - eps <= px <= max(x3, x4) + eps
        and min(y3, y4) - eps <= py <= max(y3, y4) + eps
    ):
        return (float(px), float(py))
    return None


def infinite_line_intersection(line_a, line_b, eps: float = 1e-9) -> Optional[Point]:
    p1, p2 = line_points(line_a)
    p3, p4 = line_points(line_b)
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < eps:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return (float(px), float(py))


def endpoint_direction(line: dict, endpoint: Point) -> np.ndarray:
    p1, p2 = line_points(line)
    ep = np.array(endpoint, dtype=float)
    a = np.array(p1, dtype=float)
    b = np.array(p2, dtype=float)
    other = b if np.linalg.norm(ep - a) <= np.linalg.norm(ep - b) else a
    v = ep - other
    n = np.linalg.norm(v)
    return v / n if n > 0 else direction_vector(line)
