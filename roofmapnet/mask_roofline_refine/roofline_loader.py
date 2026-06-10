from pathlib import Path

from roofmapnet.roofline_only.candidate_loader import load_roofline_candidates_from_npz


RELAXED_NPZ_DIR = Path(
    "/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_only_roofprint/"
    "relaxed_inference/roofmapnet_outputs/npz"
)
FALLBACK_NPZ_DIR = Path(
    "/media/liu/my_pssd/program/output/RoofMapNet/test/dom_test/geometry_compare/"
    "no_geometry/roofmapnet_outputs/npz"
)


def select_npz(instance_id, npz_dir=None, fallback_npz_dir=FALLBACK_NPZ_DIR):
    preferred = Path(npz_dir) if npz_dir else RELAXED_NPZ_DIR
    for directory in (preferred, Path(fallback_npz_dir)):
        path = directory / f"{instance_id}.npz"
        if path.exists():
            return path
    return None


def load_rooflines(instance_id, npz_dir=None, min_score=0.20, max_lines=300):
    npz_path = select_npz(instance_id, npz_dir=npz_dir)
    if npz_path is None:
        raise FileNotFoundError(f"No RoofMapNet NPZ found for {instance_id}")
    rooflines, source_info = load_roofline_candidates_from_npz(
        npz_path,
        prefer_raw=True,
        min_score=min_score,
        max_lines=max_lines,
        coordinate_out="xy",
    )
    source_info.update(
        {
            "min_roofline_score": float(min_score),
            "max_lines": int(max_lines),
            "coordinate_scale_to_original_image": True,
            "mask_used_for_generation": True,
            "mask_used_for_boundary_selection": True,
            "generation_method": "mask_guided_roofline_refinement",
        }
    )
    return rooflines, source_info
