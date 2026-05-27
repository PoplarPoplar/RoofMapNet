import os
import subprocess
import argparse
import json
from pathlib import Path

def validate_outputs(output_dir, instance_ids):
    """强校验输出文件是否存在"""
    output_dir = Path(output_dir)
    vis_dir = output_dir / "vis"
    npz_dir = output_dir / "npz"
    summary_path = output_dir / "run_summary.json"
    
    if not summary_path.exists():
        raise RuntimeError(f"Missing summary file: {summary_path}")
        
    for iid in instance_ids:
        # 校验 NPZ
        npz_file = npz_dir / f"{iid}.npz"
        if not npz_file.exists():
            raise RuntimeError(f"Missing NPZ file for {iid}: {npz_file}")
            
        # 校验普通可视化
        vis_file = vis_dir / f"{iid}.png"
        if not vis_file.exists():
            raise RuntimeError(f"Missing visualization PNG for {iid}: {vis_file}")
            
        # 校验 Debug 可视化
        debug_vis = vis_dir / f"{iid}_debug_ids.png"
        if not debug_vis.exists():
            raise RuntimeError(f"Missing debug visualization PNG for {iid}: {debug_vis}")

    print(f"Validation passed for {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Compare Geometry Penalty Effect")
    parser.add_argument("--instances-root", type=str, 
                        default="/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/gongan_instance_parts_dom_sam_proxy_v1/instances")
    parser.add_argument("--output-root", type=str,
                        default="/media/liu/my_pssd/program/output/RoofMapNet/test/dom_test/geometry_compare")
    parser.add_argument("--instance-ids", nargs="+", default=["instance_001", "instance_004", "instance_009"])
    parser.add_argument("--score-thresh", type=float, default=0.5)
    parser.add_argument("--geometry-min-score", type=float, default=0.2)
    parser.add_argument("--border-penalty", type=float, default=0.10)
    parser.add_argument("--angle-penalty", type=float, default=0.15)
    parser.add_argument("--short-isolated-penalty", type=float, default=0.20)
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="pretrained_models/roofmapnet.pth")
    parser.add_argument("--devices", type=str, default="0")
    
    args = parser.parse_args()
    
    instances_root = Path(args.instances_root)
    output_root = Path(args.output_root)
    no_geom_dir = output_root / "no_geometry"
    with_geom_dir = output_root / "with_geometry"
    
    output_root.mkdir(parents=True, exist_ok=True)
    
    # 准备 input_images (所有试验共用)
    input_images_dir = output_root / "input_images"
    input_images_dir.mkdir(parents=True, exist_ok=True)
    for iid in args.instance_ids:
        dom_png = instances_root / iid / "01_footprint_dom_sam" / "dom" / "result_0.png"
        target_png = input_images_dir / f"{iid}.png"
        if dom_png.exists():
            if target_png.exists() or target_png.is_symlink(): 
                target_png.unlink()
            try:
                target_png.symlink_to(dom_png)
            except Exception:
                import shutil
                shutil.copy2(dom_png, target_png)

    # Base command for infer_dom.py
    base_cmd = [
        "python", "infer_dom.py",
        args.config,
        args.checkpoint,
    ]
    
    # A. Run baseline (No geometry penalty)
    print("\n" + "="*80)
    print(f"Running A: NO GEOMETRY Penalty -> {no_geom_dir}")
    print("="*80)
    no_geom_outputs = no_geom_dir / "roofmapnet_outputs"
    cmd_no = base_cmd + [
        str(input_images_dir),
        str(no_geom_outputs),
        "--plot",
        "--score-thresh", str(args.score_thresh),
        "--devices", args.devices,
        "--save-line-analysis",
        "--debug-line-ids"
    ]
    try:
        subprocess.run(cmd_no, check=True)
        validate_outputs(no_geom_outputs, args.instance_ids)
    except Exception as e:
        print(f"Baseline run failed: {e}")
        return

    # B. Run with geometry penalty
    print("\n" + "="*80)
    print(f"Running B: WITH GEOMETRY Penalty -> {with_geom_dir}")
    print("="*80)
    with_geom_outputs = with_geom_dir / "roofmapnet_outputs"
    cmd_with = base_cmd + [
        str(input_images_dir),
        str(with_geom_outputs),
        "--plot",
        "--score-thresh", str(args.score_thresh),
        "--devices", args.devices,
        "--save-line-analysis",
        "--debug-line-ids",
        "--use-geometry-penalty",
        "--geometry-min-score", str(args.geometry_min_score),
        "--border-penalty", str(args.border_penalty),
        "--angle-penalty", str(args.angle_penalty),
        "--short-isolated-penalty", str(args.short_isolated_penalty)
    ]
    try:
        subprocess.run(cmd_with, check=True)
        validate_outputs(with_geom_outputs, args.instance_ids)
    except Exception as e:
        print(f"Geometry penalty run failed: {e}")
        return

    # 分析并打印对比结果
    print("\n" + "="*80)
    print("Geometry Penalty Comparison Summary:")
    print("="*80)
    
    try:
        with open(no_geom_outputs / "run_summary.json", 'r') as f:
            no_summary = json.load(f)
        with open(with_geom_outputs / "run_summary.json", 'r') as f:
            with_summary = json.load(f)
            
        no_dict = {Path(item['image_name']).stem: item for item in no_summary}
        with_dict = {Path(item['image_name']).stem: item for item in with_summary}
        
        for iid in args.instance_ids:
            n_item = no_dict.get(iid)
            w_item = with_dict.get(iid)
            if not n_item or not w_item:
                print(f"{iid}: Missing summary data.")
                continue
            
            n_final = n_item['num_lines_final']
            w_final = w_item['num_lines_final']
            diff = n_final - w_final
            
            print(f"Instance: {iid}")
            print(f"  - No Geometry Lines:   {n_final}")
            print(f"  - With Geometry Lines: {w_final}")
            print(f"  - Filtered Out:        {diff} lines")
            print(f"  - Removed by Border:   {w_item.get('num_removed_border', 0)}")
            print(f"  - Removed by Angle:    {w_item.get('num_removed_angle', 0)}")
            print(f"  - Removed by ISO:      {w_item.get('num_removed_short_isolated', 0)}")
            print(f"  - Baseline Vis: {n_item['vis_path']}")
            print(f"  - Geometry Vis: {w_item['vis_path']}")
            print("-" * 40)
            
    except Exception as e:
        print(f"Failed to generate comparison summary: {e}")

if __name__ == "__main__":
    main()
