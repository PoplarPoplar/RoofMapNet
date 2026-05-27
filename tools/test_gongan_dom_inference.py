import os
import subprocess
import json
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Gongan DOM Inference Test Tool")
    parser.add_argument("--instances-root", type=str, 
                        default="/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/gongan_instance_parts_dom_sam_proxy_v1/instances")
    parser.add_argument("--output-root", type=str,
                        default="/media/liu/my_pssd/program/output/RoofMapNet/test/dom_test")
    parser.add_argument("--instance-ids", nargs="+", default=["instance_001", "instance_004", "instance_009"])
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="pretrained_models/roofmapnet.pth")
    parser.add_argument("--score-thresh", type=float, default=0.2)
    parser.add_argument("--min-line-length", type=float, default=8.0)
    parser.add_argument("--nms-dist-thresh", type=float, default=4.0)
    parser.add_argument("--max-lines", type=int, default=None)
    
    # Mask & Topology filter params
    parser.add_argument("--use-mask", action="store_true", default=False, help="Enable mask filtering")
    parser.add_argument("--no-mask", action="store_false", dest="use_mask", help="Disable mask filtering")
    parser.add_argument("--min-mask-ratio", type=float, default=0.6)
    parser.add_argument("--max-outside-ratio", type=float, default=0.4)
    parser.add_argument("--endpoint-snap-dist", type=float, default=6.0)
    parser.add_argument("--min-length-for-isolated", type=float, default=25.0)
    parser.add_argument("--no-topology-filter", action="store_true")
    
    parser.add_argument("--copy-instead-of-symlink", action="store_true")
    parser.add_argument("--devices", type=str, default="0")
    
    args = parser.parse_args()
    
    # 使用 Path 处理中文及复杂路径
    instances_root = Path(args.instances_root)
    output_root = Path(args.output_root)
    input_images_dir = output_root / "input_images"
    input_masks_dir = output_root / "input_masks"
    roofmapnet_outputs_dir = output_root / "roofmapnet_outputs"
    
    input_images_dir.mkdir(parents=True, exist_ok=True)
    input_masks_dir.mkdir(parents=True, exist_ok=True)
    roofmapnet_outputs_dir.mkdir(parents=True, exist_ok=True)
    
    test_manifest = []
    
    print(f"Preparing input images from {instances_root}...")
    for instance_id in args.instance_ids:
        dom_png = instances_root / instance_id / "01_footprint_dom_sam" / "dom" / "result_0.png"
        align_json = instances_root / instance_id / "01_footprint_dom_sam" / "dom" / "result_0_dom_align.json"
        
        # Mask paths
        default_mask = instances_root / instance_id / "01_footprint_dom_sam" / "dom_sam" / "default_t0.20_e0" / "augimages" / "result_0.png"
        retry_mask = instances_root / instance_id / "01_footprint_dom_sam" / "dom_sam" / "retry_t0.15_e1" / "augimages" / "result_0.png"
        
        target_png = input_images_dir / f"{instance_id}.png"
        target_mask = input_masks_dir / f"{instance_id}.png"
        
        if dom_png.exists():
            # Handle Image
            if target_png.exists() or target_png.is_symlink():
                target_png.unlink()
                
            if args.copy_instead_of_symlink:
                import shutil
                shutil.copy2(dom_png, target_png)
                print(f"Copied {dom_png} -> {target_png}")
            else:
                try:
                    target_png.symlink_to(dom_png)
                    print(f"Symlinked {dom_png} -> {target_png}")
                except Exception as e:
                    print(f"Symlink failed, falling back to copy: {e}")
                    import shutil
                    shutil.copy2(dom_png, target_png)
                    print(f"Copied {dom_png} -> {target_png}")
            
            # Handle Mask
            mask_source_type = "missing"
            source_mask_png = ""
            mask_exists = False
            
            selected_mask = None
            if default_mask.exists():
                selected_mask = default_mask
                mask_source_type = "default"
            elif retry_mask.exists():
                selected_mask = retry_mask
                mask_source_type = "retry"
                
            if selected_mask is not None:
                source_mask_png = str(selected_mask)
                mask_exists = True
                if target_mask.exists() or target_mask.is_symlink():
                    target_mask.unlink()
                if args.copy_instead_of_symlink:
                    import shutil
                    shutil.copy2(selected_mask, target_mask)
                    print(f"Copied Mask {selected_mask} -> {target_mask}")
                else:
                    try:
                        target_mask.symlink_to(selected_mask)
                        print(f"Symlinked Mask {selected_mask} -> {target_mask}")
                    except Exception as e:
                        import shutil
                        shutil.copy2(selected_mask, target_mask)
                        print(f"Copied Mask {selected_mask} -> {target_mask}")
            
            test_manifest.append({
                "instance_id": instance_id,
                "source_dom_png": str(dom_png),
                "source_align_json": str(align_json),
                "align_json_exists": align_json.exists(),
                "test_input_image": str(target_png),
                "source_mask_png": source_mask_png,
                "mask_exists": mask_exists,
                "mask_source_type": mask_source_type
            })
        else:
            print(f"Warning: {dom_png} does not exist, skipping {instance_id}")

    manifest_path = output_root / "test_manifest.json"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(test_manifest, f, indent=4, ensure_ascii=False)
    
    print(f"\nManifest saved to {manifest_path}")
    
    if not test_manifest:
        print("No valid instances found. Exiting.")
        return

    # 调用 infer_dom.py 进行推理
    cmd = [
        "python", "infer_dom.py",
        args.config,
        args.checkpoint,
        str(input_images_dir),
        str(roofmapnet_outputs_dir),
        "--plot",
        "--score-thresh", str(args.score_thresh),
        "--min-line-length", str(args.min_line_length),
        "--nms-dist-thresh", str(args.nms_dist_thresh),
        "--devices", args.devices
    ]
    
    if args.max_lines is not None:
        cmd.extend(["--max-lines", str(args.max_lines)])
        
    if args.use_mask:
        cmd.extend([
            "--mask-dir", str(input_masks_dir),
            "--use-mask",
            "--min-mask-ratio", str(args.min_mask_ratio),
            "--max-outside-ratio", str(args.max_outside_ratio)
        ])
        
    cmd.extend([
        "--endpoint-snap-dist", str(args.endpoint_snap_dist),
        "--min-length-for-isolated", str(args.min_length_for_isolated)
    ])
    
    if args.no_topology_filter:
        cmd.append("--no-topology-filter")
    
    print(f"\nRunning inference command:\n{' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\nInference failed with error: {e}")
        return
    
    print("\n" + "="*60)
    print("Test Summary:")
    print(f"Output Root: {output_root}")
    print(f"NPZ files generated: {len(list((roofmapnet_outputs_dir / 'npz').glob('*.npz')))}")
    print(f"Vis files generated: {len(list((roofmapnet_outputs_dir / 'vis').glob('*.png')))}")
    print(f"Run Summary JSON: {roofmapnet_outputs_dir / 'run_summary.json'}")
    
    print("\nInstances Processed:")
    for item in test_manifest:
        iid = item['instance_id']
        vis_file = roofmapnet_outputs_dir / "vis" / f"{iid}.png"
        npz_file = roofmapnet_outputs_dir / "npz" / f"{iid}.npz"
        print(f"- {iid}:")
        print(f"  Mask Used: {item['mask_exists']} ({item['mask_source_type']})")
        print(f"  Vis: {vis_file if vis_file.exists() else 'N/A'}")
        print(f"  NPZ: {npz_file if npz_file.exists() else 'N/A'}")
    print("="*60)

if __name__ == "__main__":
    main()
