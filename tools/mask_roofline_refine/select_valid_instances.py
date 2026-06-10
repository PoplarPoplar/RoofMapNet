#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roofmapnet.mask_roofline_refine.mask_polygon import load_mask_polygon
from roofmapnet.mask_roofline_refine.roofline_loader import RELAXED_NPZ_DIR, select_npz
from tools.mask_roofline_refine.run_mask_roofline_refine import INSTANCES_ROOT


def parse_args():
    parser = argparse.ArgumentParser(description="Select a small mask-valid instance batch.")
    parser.add_argument("--instances-root", type=Path, default=INSTANCES_ROOT)
    parser.add_argument("--npz-dir", type=Path, default=RELAXED_NPZ_DIR)
    parser.add_argument("--max-extra", type=int, default=10)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine/selected_instances.json"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    preferred = ["instance_001", "instance_004", "instance_009"]
    selected = []
    skipped = []
    for instance_dir in sorted(args.instances_root.glob("instance_*")):
        instance_id = instance_dir.name
        polygon, _, report = load_mask_polygon(args.instances_root, instance_id)
        if polygon is None:
            skipped.append({"instance_id": instance_id, "reason": ", ".join(report["warnings"])})
            continue
        if select_npz(instance_id, npz_dir=args.npz_dir) is None:
            skipped.append({"instance_id": instance_id, "reason": "roofline NPZ missing"})
            continue
        if instance_id in preferred:
            selected.append(instance_id)
    extras = []
    for instance_dir in sorted(args.instances_root.glob("instance_*")):
        instance_id = instance_dir.name
        if instance_id in selected:
            continue
        polygon, _, report = load_mask_polygon(args.instances_root, instance_id)
        if polygon is None or select_npz(instance_id, npz_dir=args.npz_dir) is None:
            continue
        extras.append(instance_id)
        if len(extras) >= args.max_extra:
            break
    selected.extend(extras)
    data = {"selected_instances": selected, "preferred_instances": preferred, "extra_instances": extras, "skipped_instances": skipped}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
