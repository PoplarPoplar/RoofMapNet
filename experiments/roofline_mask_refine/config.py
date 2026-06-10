from dataclasses import dataclass
from pathlib import Path


DEFAULT_INSTANCES_ROOT = Path(
    "/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/"
    "gongan_instance_parts_dom_sam_proxy_v1/instances"
)
DEFAULT_OUTPUT_ROOT = Path("/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_mask")
DEFAULT_NPZ_DIRS = [
    Path("/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/batch_rooflines/roofmapnet_outputs/npz"),
    Path("/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_only_roofprint/relaxed_inference/roofmapnet_outputs/npz"),
    Path("/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_all/inference/roofmapnet_outputs/npz"),
    Path("/media/liu/my_pssd/program/output/RoofMapNet/test/dom_test/roofmapnet_outputs/npz"),
]


@dataclass(frozen=True)
class RefineConfig:
    max_angle_diff_deg: float = 10.0
    max_snap_distance_px: float = 30.0
    min_overlap_ratio: float = 0.30
    min_line_length_ratio: float = 0.25
    min_final_score: float = 0.50
    min_roofline_score: float = 0.05
    max_lines: int = 500
    dedup_angle_deg: float = 3.0
    dedup_distance_px: float = 4.0
    dedup_overlap_ratio: float = 0.80
    max_synthetic_shift_px: float = 10.0
    max_vertex_shift_px: float = 80.0
    max_area_change_ratio: float = 0.15
    min_base_iou: float = 0.80
    min_edge_length_px: float = 5.0
    min_angle_deg: float = 8.0
    max_hausdorff_px: float = 120.0
    plot_dpi: int = 160
