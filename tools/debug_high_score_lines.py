import os
import subprocess
import json
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Debug High Score Error Lines")
    parser.add_argument("--instances-root", type=str, 
                        default="/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/gongan_instance_parts_dom_sam_proxy_v1/instances")
    parser.add_argument("--output-root", type=str,
                        default="/media/liu/my_pssd/program/output/RoofMapNet/test/dom_test/high_score_debug")
    parser.add_argument("--instance-ids", nargs="+", default=["instance_001", "instance_004", "instance_009"])
    parser.add_argument("--score-thresh", type=float, default=0.5)
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="pretrained_models/roofmapnet.pth")
    parser.add_argument("--devices", type=str, default="0")
    
    args = parser.parse_args()
    
    instances_root = Path(args.instances_root)
    output_root = Path(args.output_root)
    input_images_dir = output_root / "input_images"
    roofmapnet_outputs_dir = output_root / "roofmapnet_outputs"
    
    input_images_dir.mkdir(parents=True, exist_ok=True)
    roofmapnet_outputs_dir.mkdir(parents=True, exist_ok=True)
    
    test_manifest = []
    
    print(f"Preparing input images from {instances_root}...")
    for instance_id in args.instance_ids:
        dom_png = instances_root / instance_id / "01_footprint_dom_sam" / "dom" / "result_0.png"
        target_png = input_images_dir / f"{instance_id}.png"
        
        if dom_png.exists():
            if target_png.exists() or target_png.is_symlink():
                target_png.unlink()
            
            try:
                target_png.symlink_to(dom_png)
                print(f"Symlinked {dom_png} -> {target_png}")
            except Exception as e:
                import shutil
                shutil.copy2(dom_png, target_png)
                print(f"Copied {dom_png} -> {target_png}")
                
            test_manifest.append({
                "instance_id": instance_id,
                "source_dom_png": str(dom_png),
                "test_input_image": str(target_png)
            })
        else:
            print(f"Warning: {dom_png} does not exist, skipping {instance_id}")

    with open(output_root / "test_manifest.json", 'w', encoding='utf-8') as f:
        json.dump(test_manifest, f, indent=4, ensure_ascii=False)
        
    if not test_manifest:
        print("No valid instances found.")
        return

    # 调用 infer_dom.py 开启分析模式
    cmd = [
        "python", "infer_dom.py",
        args.config,
        args.checkpoint,
        str(input_images_dir),
        str(roofmapnet_outputs_dir),
        "--plot",
        "--score-thresh", str(args.score_thresh),
        "--devices", args.devices,
        "--save-line-analysis",
        "--debug-line-ids"
    ]
    
    print(f"\nRunning debug inference command:\n{' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Debug inference failed: {e}")
        return
        
    print("\n" + "="*60)
    print("Debug Results Summary:")
    print(f"Output Root: {output_root}")
    print(f"Analysis files: {len(list((roofmapnet_outputs_dir / 'analysis').glob('*.json')))}")
    print("="*60)

if __name__ == "__main__":
    main()
