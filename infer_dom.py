#!/usr/bin/env python3
import os
import sys
import argparse
from pathlib import Path
import torch
import numpy as np
from roofmapnet.dom_dataset import DomPatchDataset
from roofmapnet.dom_inference import build_roofmapnet_model, run_dom_inference

def main():
    parser = argparse.ArgumentParser(description="RoofMapNet DOM Pure Inference")
    parser.add_argument("config", type=str, help="Path to the yaml hyper-parameter file")
    parser.add_argument("checkpoint", type=str, help="Path to the checkpoint")
    parser.add_argument("image_dir", type=str, help="Path to the directory containing images")
    parser.add_argument("output_dir", type=str, help="Path to the output directory")
    
    parser.add_argument("-d", "--devices", type=str, default="0", help="Comma separated GPU devices")
    parser.add_argument("--plot", action="store_true", help="Plot the result")
    parser.add_argument("--score-thresh", type=float, default=0.2, help="Confidence threshold")
    parser.add_argument("--min-line-length", type=float, default=8.0, help="Minimum line length")
    parser.add_argument("--nms-dist-thresh", type=float, default=4.0, help="NMS distance threshold")
    parser.add_argument("--max-lines", type=int, default=None, help="Maximum number of lines to keep")
    parser.add_argument("--mask-dir", type=str, default=None, help="Path to the directory containing masks")
    parser.add_argument("--use-mask", action="store_true", help="Enable mask filtering (Must be explicitly set, even if --mask-dir is provided)")
    parser.add_argument("--min-mask-ratio", type=float, default=0.6, help="Minimum ratio of line points inside mask")
    parser.add_argument("--max-outside-ratio", type=float, default=0.4, help="Maximum ratio of line points outside mask")
    parser.add_argument("--endpoint-snap-dist", type=float, default=6.0, help="Endpoint snap distance for isolated line check")
    parser.add_argument("--min-length-for-isolated", type=float, default=25.0, help="Minimum length to keep an isolated line")
    parser.add_argument("--no-topology-filter", action="store_true", help="Disable isolated topology filter")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of workers")
    parser.add_argument("--save-line-analysis", action="store_true", help="Save detailed geometric analysis")
    parser.add_argument("--debug-line-ids", action="store_true", help="Output additional visualization with line IDs")
    
    # Geometry Penalty Params
    parser.add_argument("--use-geometry-penalty", action="store_true", help="Enable geometric soft filtering")
    parser.add_argument("--geometry-min-score", type=float, default=0.2, help="Minimum adjusted score to keep a line")
    parser.add_argument("--border-penalty", type=float, default=0.10, help="Score penalty for lines near border")
    parser.add_argument("--angle-penalty", type=float, default=0.15, help="Score penalty for direction outliers")
    parser.add_argument("--short-isolated-penalty", type=float, default=0.20, help="Score penalty for short isolated lines")
    parser.add_argument("--angle-penalty-score-upper", type=float, default=0.65)
    parser.add_argument("--angle-penalty-length-upper", type=float, default=35.0)
    parser.add_argument("--border-penalty-length-upper", type=float, default=40.0)
    
    args = parser.parse_args()
    
    # 设置设备
    os.environ["CUDA_VISIBLE_DEVICES"] = args.devices
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {args.devices}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
        
    # 构建模型
    model = build_roofmapnet_model(args.config, args.checkpoint, device)
    
    # 构建数据集
    dataset = DomPatchDataset(args.image_dir)
    
    if len(dataset) == 0:
        print(f"No images found in {args.image_dir}")
        return
        
    # 运行推理
    summary_path = run_dom_inference(
        model,
        dataset,
        args.output_dir,
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        plot=args.plot,
        score_thresh=args.score_thresh,
        min_line_length=args.min_line_length,
        nms_dist_thresh=args.nms_dist_thresh,
        max_lines=args.max_lines,
        mask_dir=args.mask_dir,
        use_mask=args.use_mask,
        min_mask_ratio=args.min_mask_ratio,
        max_outside_ratio=args.max_outside_ratio,
        endpoint_snap_dist=args.endpoint_snap_dist,
        min_length_for_isolated=args.min_length_for_isolated,
        use_topology_filter=not args.no_topology_filter,
        save_line_analysis=args.save_line_analysis,
        use_geometry_penalty=args.use_geometry_penalty,
        geometry_min_score=args.geometry_min_score,
        border_penalty=args.border_penalty,
        angle_penalty=args.angle_penalty,
        short_isolated_penalty=args.short_isolated_penalty,
        angle_penalty_score_upper=args.angle_penalty_score_upper,
        angle_penalty_length_upper=args.angle_penalty_length_upper,
        border_penalty_length_upper=args.border_penalty_length_upper
    )
    
    # 如果开启了 debug-line-ids，在推理后额外处理可视化
    if args.debug_line_ids and (args.save_line_analysis or args.use_geometry_penalty):
        from roofmapnet.utils import plot_results_with_line_ids
        import json
        
        with open(summary_path, 'r') as f:
            summary = json.load(f)
            
        print(f"\nGenerating debug ID visualizations...")
        for item in summary:
            if item.get("analysis_json_path"):
                with open(item["analysis_json_path"], 'r') as f_an:
                    analysis = json.load(f_an)
                
                # 从 NPZ 加载 lines 和 scores
                npz_data = np.load(item["npz_path"])
                lines = npz_data["lines"]
                scores = npz_data["score"]
                
                debug_vis_path = Path(args.output_dir) / "vis" / f"{Path(item['image_name']).stem}_debug_ids.png"
                plot_results_with_line_ids(
                    item["image_path"],
                    lines,
                    scores,
                    debug_vis_path,
                    threshold=0.0,
                    line_analysis=analysis
                )
                print(f"Debug vis saved: {debug_vis_path}")

    
    print(f"\nInference finished.")
    print(f"Outputs saved to: {args.output_dir}")
    print(f"Summary saved to: {summary_path}")

if __name__ == "__main__":
    main()
