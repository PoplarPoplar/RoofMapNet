#!/usr/bin/env python3
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_INSTANCES_ROOT = Path(
    "/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/"
    "gongan_instance_parts_dom_sam_proxy_v1/instances"
)


def _link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src)
        return "symlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare relaxed RoofMapNet roofline candidates.")
    parser.add_argument("--instance-ids", nargs="+", default=["instance_001", "instance_004", "instance_009"])
    parser.add_argument("--instances-root", type=Path, default=DEFAULT_INSTANCES_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_only_roofprint/relaxed_inference"),
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--checkpoint", default="pretrained_models/roofmapnet.pth")
    parser.add_argument("--score-thresh", type=float, default=0.05)
    parser.add_argument("--min-line-length", type=float, default=3.0)
    parser.add_argument("--nms-dist-thresh", type=float, default=2.0)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--skip-inference", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_root = args.output_root
    input_dir = output_root / "input_images"
    infer_output_dir = output_root / "roofmapnet_outputs"
    manifest = {
        "instances_root": str(args.instances_root),
        "output_root": str(output_root),
        "input_images_dir": str(input_dir),
        "roofmapnet_outputs_dir": str(infer_output_dir),
        "instance_ids": args.instance_ids,
        "prepared_inputs": [],
        "command": [],
        "returncode": None,
    }

    for instance_id in args.instance_ids:
        src = args.instances_root / instance_id / "01_footprint_dom_sam" / "dom" / "result_0.png"
        dst = input_dir / f"{instance_id}.png"
        if not src.exists():
            raise FileNotFoundError(f"DOM image not found for {instance_id}: {src}")
        mode = _link_or_copy(src, dst)
        manifest["prepared_inputs"].append({"instance_id": instance_id, "source": str(src), "target": str(dst), "mode": mode})

    cmd = [
        args.python_bin,
        "infer_dom.py",
        args.config,
        args.checkpoint,
        str(input_dir),
        str(infer_output_dir),
        "--plot",
        "--score-thresh",
        str(args.score_thresh),
        "--min-line-length",
        str(args.min_line_length),
        "--nms-dist-thresh",
        str(args.nms_dist_thresh),
        "--no-topology-filter",
        "--save-line-analysis",
        "--debug-line-ids",
        "--devices",
        args.devices,
    ]
    manifest["command"] = cmd

    if args.skip_inference:
        manifest["skipped_inference"] = True
    else:
        result = subprocess.run(cmd, text=True)
        manifest["returncode"] = result.returncode
        if result.returncode != 0:
            manifest_path = output_root / "relaxed_inference_manifest.json"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
            raise RuntimeError(f"relaxed inference failed with return code {result.returncode}; manifest saved to {manifest_path}")

    manifest_path = output_root / "relaxed_inference_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Relaxed inference manifest saved: {manifest_path}")


if __name__ == "__main__":
    main()

