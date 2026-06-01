from pathlib import Path

import numpy as np
from skimage import io, measure


DEFAULT_MASK_REL = Path("01_footprint_dom_sam/dom_sam/default_t0.20_e0/augimages/result_0.png")
RETRY_MASK_REL = Path("01_footprint_dom_sam/dom_sam/retry_t0.15_e1/augimages/result_0.png")


def find_mask_path(instances_root, instance_id):
    instance_dir = Path(instances_root) / instance_id
    for source_type, rel in (("default", DEFAULT_MASK_REL), ("retry", RETRY_MASK_REL)):
        path = instance_dir / rel
        if path.exists():
            return path, source_type
    return None, "missing"


def _largest_polygon(geometry):
    if geometry.is_empty:
        return None
    if geometry.geom_type == "Polygon":
        return geometry
    polygons = [g for g in getattr(geometry, "geoms", []) if g.geom_type == "Polygon"]
    return max(polygons, key=lambda g: g.area) if polygons else None


def _polygon_from_mask(mask_path, simplify_tolerance, min_area):
    try:
        from shapely.geometry import Polygon
    except ImportError as exc:
        raise RuntimeError("Shapely is required for mask polygon extraction.") from exc

    image = np.asarray(io.imread(mask_path))
    if image.ndim == 3:
        image = image[..., :3].mean(axis=2)
    threshold = 0.5 if image.max(initial=0) <= 1.0 else 127.0
    binary = image > threshold
    labels = measure.label(binary, connectivity=2)
    regions = measure.regionprops(labels)
    if not regions:
        return None, binary, 0, "mask empty"
    largest = max(regions, key=lambda r: r.area)
    largest_binary = labels == largest.label
    contours = measure.find_contours(largest_binary.astype(float), 0.5)
    if not contours:
        return None, largest_binary, int(largest.area), "mask contour missing"
    contour = max(contours, key=len)
    polygon = Polygon([(float(x), float(y)) for y, x in contour])
    polygon = _largest_polygon(polygon.buffer(0))
    if polygon is None or polygon.area < min_area:
        return None, largest_binary, int(largest.area), "mask polygon missing or too small"
    polygon = _largest_polygon(polygon.simplify(float(simplify_tolerance), preserve_topology=True))
    return polygon, largest_binary, int(largest.area), None


def load_mask_polygon(instances_root, instance_id, simplify_tolerance=2.0, min_area=100.0):
    instance_dir = Path(instances_root) / instance_id
    report = {
        "mask_path": None,
        "mask_source_type": "missing",
        "mask_area": 0,
        "polygon_area": 0.0,
        "num_vertices": 0,
        "valid": False,
        "warnings": [],
    }
    attempts = []
    for source_type, rel in (("default", DEFAULT_MASK_REL), ("retry", RETRY_MASK_REL)):
        mask_path = instance_dir / rel
        if not mask_path.exists():
            continue
        polygon, binary, mask_area, warning = _polygon_from_mask(mask_path, simplify_tolerance, min_area)
        if warning:
            attempts.append(f"{source_type}: {warning}")
            continue
        report["mask_path"] = str(mask_path)
        report["mask_source_type"] = source_type
        report["mask_area"] = mask_area
        if attempts:
            report["warnings"].extend(attempts)
            report["warnings"].append(f"using {source_type} mask fallback")
        break
    else:
        report["warnings"].extend(attempts or ["mask missing"])
        return None, None, report

    report.update(
        {
            "polygon_area": float(polygon.area),
            "num_vertices": max(len(polygon.exterior.coords) - 1, 0),
            "valid": bool(polygon.is_valid),
        }
    )
    if not polygon.is_valid:
        report["warnings"].append("mask polygon invalid")
    return polygon, binary, report
