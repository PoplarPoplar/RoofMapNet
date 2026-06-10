#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from roofmapnet.mask_roofline_refine.mask_polygon import DEFAULT_MASK_REL, RETRY_MASK_REL, load_mask_polygon
from tools.mask_roofline_refine.run_mask_roofline_refine import INSTANCES_ROOT


def parse_args():
    parser = argparse.ArgumentParser(description="Check existing DOM/SAM masks without modifying Roofer.")
    parser.add_argument("--instances-root", type=Path, default=INSTANCES_ROOT)
    parser.add_argument("--output-root", type=Path, default=Path("/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/mask_check"))
    return parser.parse_args()


def main():
    args = parse_args()
    valid, invalid, missing = [], [], []
    for instance_dir in sorted(args.instances_root.glob("instance_*")):
        instance_id = instance_dir.name
        paths = [instance_dir / DEFAULT_MASK_REL, instance_dir / RETRY_MASK_REL]
        if not any(path.exists() for path in paths):
            missing.append({"instance_id": instance_id, "reason": "default and retry mask missing"})
            continue
        polygon, _, report = load_mask_polygon(args.instances_root, instance_id)
        item = {"instance_id": instance_id, **report}
        (valid if polygon is not None else invalid).append(item)
    args.output_root.mkdir(parents=True, exist_ok=True)
    for name, data in (("valid_masks.json", valid), ("invalid_masks.json", invalid), ("missing_masks.json", missing)):
        with open(args.output_root / name, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
    summary = {"valid": len(valid), "invalid": len(invalid), "missing": len(missing), "mask_regeneration_script_found": False, "recommendation": "Rerun the external DOM/SAM mask pipeline for invalid_masks.json and missing_masks.json; no generator exists in RoofMapNet."}
    with open(args.output_root / "mask_check_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
