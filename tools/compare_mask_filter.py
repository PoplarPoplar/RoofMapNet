"""
该脚本仅用于对比实验。正式 baseline 不依赖 mask。
当 mask 质量不稳定时，不建议将 with-mask 结果作为最终结果。
"""
import os
import subprocess
import argparse
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Compare Mask Filter Effect")
    parser.add_argument("--instances-root", type=str, 
                        default="/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/gongan_instance_parts_dom_sam_proxy_v1/instances")
    parser.add_argument("--output-root", type=str,
                        default="/media/liu/my_pssd/program/output/RoofMapNet/test/dom_test/mask_compare")
    parser.add_argument("--instance-ids", nargs="+", default=["instance_001", "instance_004", "instance_009"])
    parser.add_argument("--score-thresh", type=float, default=0.2)
    parser.add_argument("--min-line-length", type=float, default=8.0)
    parser.add_argument("--nms-dist-thresh", type=float, default=4.0)
    parser.add_argument("--min-mask-ratio", type=float, default=0.6)
    parser.add_argument("--max-outside-ratio", type=float, default=0.4)
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="pretrained_models/roofmapnet.pth")
    parser.add_argument("--devices", type=str, default="0")
    
    args = parser.parse_args()
    
    output_root = Path(args.output_root)
    no_mask_dir = output_root / "no_mask"
    with_mask_dir = output_root / "with_mask"
    
    output_root.mkdir(parents=True, exist_ok=True)
    
    # 共同的基础命令参数
    base_cmd = [
        "python", "tools/test_gongan_dom_inference.py",
        "--instances-root", args.instances_root,
        "--instance-ids", *args.instance_ids,
        "--config", args.config,
        "--checkpoint", args.checkpoint,
        "--score-thresh", str(args.score_thresh),
        "--min-line-length", str(args.min_line_length),
        "--nms-dist-thresh", str(args.nms_dist_thresh),
        "--devices", args.devices
    ]
    
    print("\n" + "="*80)
    print(f"Running A: NO MASK Filter -> {no_mask_dir}")
    print("="*80)
    cmd_no_mask = base_cmd + [
        "--output-root", str(no_mask_dir),
        "--no-mask",
        "--no-topology-filter"
    ]
    try:
        subprocess.run(cmd_no_mask, check=True)
    except subprocess.CalledProcessError as e:
        print(f"No mask run failed: {e}")
        return

    print("\n" + "="*80)
    print(f"Running B: WITH MASK & TOPOLOGY Filter -> {with_mask_dir}")
    print("="*80)
    cmd_with_mask = base_cmd + [
        "--output-root", str(with_mask_dir),
        "--use-mask",
        "--min-mask-ratio", str(args.min_mask_ratio),
        "--max-outside-ratio", str(args.max_outside_ratio)
        # 拓扑过滤默认开启
    ]
    try:
        subprocess.run(cmd_with_mask, check=True)
    except subprocess.CalledProcessError as e:
        print(f"With mask run failed: {e}")
        return

    # 分析并打印对比结果
    print("\n" + "="*80)
    print("Comparison Summary:")
    print("="*80)
    
    try:
        with open(no_mask_dir / "roofmapnet_outputs" / "run_summary.json", 'r') as f:
            no_mask_summary = json.load(f)
        with open(with_mask_dir / "roofmapnet_outputs" / "run_summary.json", 'r') as f:
            with_mask_summary = json.load(f)
            
        no_mask_dict = {Path(item['image_name']).stem: item for item in no_mask_summary}
        with_mask_dict = {Path(item['image_name']).stem: item for item in with_mask_summary}
        
        for iid in args.instance_ids:
            nm_item = no_mask_dict.get(iid)
            wm_item = with_mask_dict.get(iid)
            
            if not nm_item or not wm_item:
                print(f"{iid}: Missing summary data.")
                continue
                
            nm_final = nm_item['num_lines_final']
            wm_final = wm_item['num_lines_final']
            diff = nm_final - wm_final
            
            print(f"Instance: {iid}")
            print(f"  - No Mask Lines:   {nm_final}")
            print(f"  - With Mask Lines: {wm_final}")
            print(f"  - Filtered Out:    {diff} lines")
            print(f"  - No Mask Vis:     {nm_item['vis_path']}")
            print(f"  - With Mask Vis:   {wm_item['vis_path']}")
            print("-" * 40)
            
    except Exception as e:
        print(f"Failed to generate comparison summary: {e}")

if __name__ == "__main__":
    main()
