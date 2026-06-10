import os
import subprocess
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Sweep Gongan DOM Inference Thresholds")
    parser.add_argument("--instances-root", type=str, 
                        default="/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/gongan_instance_parts_dom_sam_proxy_v1/instances")
    parser.add_argument("--output-root", type=str,
                        default="/media/liu/my_pssd/program/output/RoofMapNet/test/dom_test/threshold_sweep")
    parser.add_argument("--instance-ids", nargs="+", default=["instance_001", "instance_004", "instance_009"])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5])
    parser.add_argument("--min-line-length", type=float, default=8.0)
    parser.add_argument("--nms-dist-thresh", type=float, default=4.0)
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="pretrained_models/roofmapnet.pth")
    parser.add_argument("--devices", type=str, default="0")
    
    args = parser.parse_args()
    
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    
    for thresh in args.thresholds:
        thresh_dir = output_root / f"score_{thresh}"
        print(f"\n" + "="*80)
        print(f"Running sweep for score_thresh={thresh} -> {thresh_dir}")
        print("="*80)
        
        cmd = [
            "python", "tools/test_gongan_dom_inference.py",
            "--instances-root", args.instances_root,
            "--output-root", str(thresh_dir),
            "--instance-ids", *args.instance_ids,
            "--config", args.config,
            "--checkpoint", args.checkpoint,
            "--score-thresh", str(thresh),
            "--min-line-length", str(args.min_line_length),
            "--nms-dist-thresh", str(args.nms_dist_thresh),
            "--devices", args.devices
        ]
        if args.max_lines is not None:
            cmd.extend(["--max-lines", str(args.max_lines)])
            
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Sweep failed for thresh {thresh}: {e}")
            continue

    print(f"\nAll sweeps finished. Results saved to {args.output_root}")

if __name__ == "__main__":
    main()
