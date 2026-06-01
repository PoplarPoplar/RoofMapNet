#!/usr/bin/env python3
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

OUTPUT_ROOT = Path("/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/batch_rooflines")
INSTANCES_ROOT = Path(
    "/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/"
    "gongan_instance_parts_dom_sam_proxy_v1/instances"
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare a bounded RoofMapNet roofline NPZ batch.")
    parser.add_argument("--instances-root", type=Path, default=INSTANCES_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--checkpoint", default="pretrained_models/roofmapnet.pth")
    parser.add_argument("--devices", default="0")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--python-bin", default=sys.executable)
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = args.output_root / "input_images"
    npz_dir = args.output_root / "roofmapnet_outputs" / "npz"
    missing, existing, prepared = [], [], []
    input_dir.mkdir(parents=True, exist_ok=True)
    for stale_input in input_dir.iterdir():
        if stale_input.is_file() or stale_input.is_symlink():
            stale_input.unlink()
    instance_dirs = sorted(args.instances_root.glob("instance_*"))
    if not args.run_all:
        instance_dirs = instance_dirs[: args.limit]
    for instance_dir in instance_dirs:
        instance_id = instance_dir.name
        dom = instance_dir / "01_footprint_dom_sam" / "dom" / "result_0.png"
        npz = npz_dir / f"{instance_id}.npz"
        if not dom.exists():
            missing.append(instance_id)
            continue
        if args.skip_existing and npz.exists() and npz.stat().st_size > 0:
            existing.append(instance_id)
            continue
        target = input_dir / f"{instance_id}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        try:
            target.symlink_to(dom)
            mode = "symlink"
        except OSError:
            shutil.copy2(dom, target)
            mode = "copy"
        prepared.append({"instance_id": instance_id, "source": str(dom), "target": str(target), "mode": mode})
    command = [
        args.python_bin, "infer_dom.py", args.config, args.checkpoint, str(input_dir), str(args.output_root / "roofmapnet_outputs"),
        "--score-thresh", "0.15", "--min-line-length", "5", "--nms-dist-thresh", "3",
        "--plot", "--save-line-analysis", "--debug-line-ids", "--devices", args.devices,
    ]
    manifest = {"prepared_inputs": prepared, "command": command, "run_all": args.run_all, "limit": args.limit}
    write_json(args.output_root / "batch_manifest.json", manifest)
    write_json(args.output_root / "missing_dom_instances.json", missing)
    write_json(args.output_root / "skipped_existing_instances.json", existing)
    if prepared and not args.prepare_only:
        subprocess.run(command, check=True)
    processed = sorted(
        set(existing)
        | {item["instance_id"] for item in prepared if (npz_dir / f"{item['instance_id']}.npz").exists()}
    )
    write_json(args.output_root / "processed_instances.json", processed)
    print(json.dumps({"prepared": len(prepared), "processed": processed, "missing_dom": missing, "skipped_existing": existing}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
