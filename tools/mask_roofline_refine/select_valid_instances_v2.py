#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roofmapnet.mask_roofline_refine.mask_polygon import load_mask_polygon
from tools.mask_roofline_refine.run_mask_roofline_refine import INSTANCES_ROOT

NPZ_DIR = Path("/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/batch_rooflines/roofmapnet_outputs/npz")


def main():
    parser = argparse.ArgumentParser(description="Select a bounded V2 batch with DOM, NPZ and valid mask.")
    parser.add_argument("--instances-root", type=Path, default=INSTANCES_ROOT)
    parser.add_argument("--npz-dir", type=Path, default=NPZ_DIR)
    parser.add_argument("--max-instances", type=int, default=15)
    parser.add_argument("--output-json", type=Path, default=Path("/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/selected_instances.json"))
    args = parser.parse_args()
    selected, skipped = [], []
    for instance_dir in sorted(args.instances_root.glob("instance_*")):
        instance_id = instance_dir.name
        dom = instance_dir / "01_footprint_dom_sam" / "dom" / "result_0.png"
        npz = args.npz_dir / f"{instance_id}.npz"
        polygon, _, report = load_mask_polygon(args.instances_root, instance_id)
        reasons = []
        if not dom.exists():
            reasons.append("DOM missing")
        if not npz.exists():
            reasons.append("roofline NPZ missing")
        if polygon is None or polygon.area <= 100:
            reasons.append("mask invalid")
        if reasons:
            skipped.append({"instance_id": instance_id, "reasons": reasons})
        elif len(selected) < args.max_instances:
            selected.append(instance_id)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    data = {"selected_instances": selected, "skipped_instances": skipped}
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
