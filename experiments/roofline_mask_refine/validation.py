from .geometry_utils import (
    ensure_ccw,
    hausdorff_distance,
    is_simple_polygon,
    max_vertex_shift,
    min_edge_length,
    min_turn_angle,
    polygon_area,
    polygon_iou,
)


def validate_polygon(base_polygon_px, refined_polygon_px, config):
    base = ensure_ccw(base_polygon_px)
    refined = ensure_ccw(refined_polygon_px)
    area_base = polygon_area(base)
    area_refined = polygon_area(refined)
    area_change = abs(area_refined - area_base) / max(area_base, 1e-9)
    iou = polygon_iou(base, refined)
    vertex_shift = max_vertex_shift(base, refined)
    min_len = min_edge_length(refined)
    min_angle = min_turn_angle(refined)
    hausdorff = hausdorff_distance(base, refined)

    failures = []
    if len(base) != len(refined):
        failures.append("vertex_count_changed")
    if area_refined <= 1e-9:
        failures.append("non_positive_area")
    if not is_simple_polygon(refined):
        failures.append("self_intersection")
    if area_change > config.max_area_change_ratio:
        failures.append("area_change")
    if iou < config.min_base_iou:
        failures.append("base_iou")
    if vertex_shift > config.max_vertex_shift_px:
        failures.append("vertex_shift")
    if min_len < config.min_edge_length_px:
        failures.append("short_edge")
    if min_angle < config.min_angle_deg:
        failures.append("sharp_angle")
    if hausdorff > config.max_hausdorff_px:
        failures.append("hausdorff")

    return {
        "polygon_valid": not failures,
        "validation_failures": failures,
        "area_base": float(area_base),
        "area_refined": float(area_refined),
        "area_change_ratio": float(area_change),
        "base_refined_iou": float(iou),
        "max_vertex_shift_px": float(vertex_shift),
        "min_edge_length_px": float(min_len),
        "min_turn_angle_deg": float(min_angle),
        "hausdorff_px": float(hausdorff),
    }


def apply_global_fallback_if_needed(base_polygon_px, refined_polygon_px, config):
    report = validate_polygon(base_polygon_px, refined_polygon_px, config)
    if report["polygon_valid"]:
        return refined_polygon_px, report
    fallback_report = validate_polygon(base_polygon_px, base_polygon_px, config)
    fallback_report.update(
        {
            "polygon_valid": True,
            "used_global_fallback": True,
            "global_fallback_reason": ",".join(report["validation_failures"]),
            "failed_refined_metrics": report,
        }
    )
    return base_polygon_px, fallback_report
