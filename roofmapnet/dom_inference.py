import os
import json
import csv
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from skimage import io

from roofmapnet.config import C, M
from roofmapnet.utils import recursive_to, plot_results
from roofmapnet.models.regression import MultitaskHead
from roofmapnet.models.roofmapnet import RoofMapNet
from roofmapnet.datasets import collate
from roofmapnet.line_postprocess import postprocess_lines, apply_geometry_penalty
from roofmapnet.line_analysis import analyze_lines

def build_roofmapnet_model(config_file, checkpoint_path, device):
    """构建模型并加载权重"""
    # 加载配置
    with open(config_file, 'r') as f:
        config_data = yaml.safe_load(f)
    C.update(config_data)
    M.update(C.model)
    
    # 构建模型
    if M.backbone == "stacked_hourglass":
        model = RoofMapNet(
            depth=M.depth,
            head=lambda c_in, c_out: MultitaskHead(c_in, c_out),
            num_stacks=M.num_stacks,
            num_blocks=M.num_blocks,
            num_classes=sum(sum(M.head_size, [])),
        )
    else:
        raise NotImplementedError(f"Backbone {M.backbone} not implemented")
        
    # 加载权重
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    return model

def save_prediction_npz(preds_raw, preds_post, meta, output_path, params, stats, geometry_results=None):
    """保存预测结果到 NPZ 文件，包含原始、基础后处理以及可选的几何重评分结果"""
    save_dict = {
        "lines_raw": preds_raw["lines"].cpu().numpy(),
        "score_raw": preds_raw["score"].cpu().numpy(),
        "lines": preds_post["lines"],
        "score": preds_post["score"],
        "image_path": meta["image_path"],
        "image_name": meta["image_name"],
        "original_height": meta["original_height"],
        "original_width": meta["original_width"],
        "input_height": meta["input_height"],
        "input_width": meta["input_width"],
        "resized": meta["resized"],
        "score_thresh": params.get("score_thresh"),
        "min_line_length": params.get("min_line_length"),
        "nms_dist_thresh": params.get("nms_dist_thresh"),
        "mask_path": params.get("mask_path", ""),
        "use_mask": params.get("use_mask", False),
        "min_mask_ratio": params.get("min_mask_ratio"),
        "max_outside_ratio": params.get("max_outside_ratio"),
        "endpoint_snap_dist": params.get("endpoint_snap_dist"),
        "min_length_for_isolated": params.get("min_length_for_isolated")
    }
    
    if geometry_results:
        save_dict.update({
            "lines_before_geometry": geometry_results["lines_before"],
            "score_before_geometry": geometry_results["score_before"],
            "adjusted_score": geometry_results["adjusted_scores"],
            "penalty_info": json.dumps(geometry_results["penalty_info"])
        })
    
    # stringify the stats dictionary
    save_dict["postprocess_stats"] = json.dumps(stats)
    
    np.savez(output_path, **save_dict)

def run_dom_inference(
    model,
    dataset,
    output_dir,
    device,
    batch_size=1,
    num_workers=0,
    plot=True,
    score_thresh=0.2,
    min_line_length=8.0,
    nms_dist_thresh=4.0,
    max_lines=None,
    mask_dir=None,
    use_mask=False,
    min_mask_ratio=0.6,
    max_outside_ratio=0.4,
    endpoint_snap_dist=6.0,
    min_length_for_isolated=25.0,
    use_topology_filter=True,
    save_line_analysis=False,
    use_geometry_penalty=False,
    geometry_min_score=0.2,
    border_penalty=0.10,
    angle_penalty=0.15,
    short_isolated_penalty=0.20,
    angle_penalty_score_upper=0.65,
    angle_penalty_length_upper=35.0,
    border_penalty_length_upper=40.0
):
    """执行推理流程，包含后处理、几何重评分和特征分析"""
    output_dir = Path(output_dir)
    npz_dir = output_dir / "npz"
    vis_dir = output_dir / "vis"
    analysis_dir = output_dir / "analysis"
    
    npz_dir.mkdir(parents=True, exist_ok=True)
    if plot:
        vis_dir.mkdir(parents=True, exist_ok=True)
    if save_line_analysis or use_geometry_penalty:
        analysis_dir.mkdir(parents=True, exist_ok=True)
        
    loader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=batch_size,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    summary_list = []
    post_params = {
        "score_thresh": score_thresh,
        "min_line_length": min_line_length,
        "nms_dist_thresh": nms_dist_thresh,
        "max_lines": max_lines,
        "use_mask": use_mask,
        "min_mask_ratio": min_mask_ratio,
        "max_outside_ratio": max_outside_ratio,
        "endpoint_snap_dist": endpoint_snap_dist,
        "min_length_for_isolated": min_length_for_isolated,
        "use_topology_filter": use_topology_filter
    }
    
    for batch_idx, (images, metas, targets) in enumerate(loader):
        with torch.no_grad():
            input_dict = {
                "image": images.to(device),
                "meta": metas,
                "target": {},
                "mode": "inference",
            }
            
            output = model(input_dict)
            preds_batch = output["preds"]
            
            for i in range(images.shape[0]):
                meta = metas[i]
                image_name = meta["image_name"]
                image_name_stem = Path(image_name).stem
                npz_path = npz_dir / f"{image_name_stem}.npz"
                
                # 提取单条原始预测结果
                preds_raw = {k: v[i] for k, v in preds_batch.items()}
                lines_raw = preds_raw["lines"].cpu().numpy()
                scores_raw = preds_raw["score"].cpu().numpy()
                
                # 寻找 Mask
                mask_np = None
                mask_path_str = ""
                mask_exists = False
                
                if mask_dir:
                    mask_path = Path(mask_dir) / Path(image_name).name
                    if mask_path.exists():
                        try:
                            mask_np = io.imread(str(mask_path))
                            mask_path_str = str(mask_path)
                            mask_exists = True
                        except Exception as e:
                            print(f"Failed to read mask {mask_path}: {e}")
                    else:
                        if use_mask:
                            print(f"Mask not found at: {mask_path}")
                
                curr_post_params = post_params.copy()
                curr_post_params["mask_path"] = mask_path_str
                
                # 1. 执行基础后处理
                lines_post, scores_post, stats = postprocess_lines(
                    lines_raw,
                    scores_raw,
                    score_thresh=score_thresh,
                    min_line_length=min_line_length,
                    nms_dist_thresh=nms_dist_thresh,
                    max_lines=max_lines,
                    mask=mask_np,
                    use_mask=use_mask,
                    min_mask_ratio=min_mask_ratio,
                    max_outside_ratio=max_outside_ratio,
                    endpoint_snap_dist=endpoint_snap_dist,
                    min_length_for_isolated=min_length_for_isolated,
                    use_topology_filter=use_topology_filter
                )
                
                # 2. 线段几何分析与惩罚
                analysis_results = []
                geometry_results = None
                num_before_geometry = len(lines_post)
                num_removed_by_geom = 0
                num_rem_border = 0
                num_rem_angle = 0
                num_rem_short_iso = 0
                dominant_angles = []
                
                if use_geometry_penalty or save_line_analysis:
                    image_shape = (meta["original_height"], meta["original_width"])
                    analysis_results = analyze_lines(
                        lines_post,
                        scores_post,
                        image_shape=image_shape,
                        mask=mask_np,
                        endpoint_snap_dist=endpoint_snap_dist,
                        short_length=15.0,
                        border_dist=5.0
                    )
                    
                    if use_geometry_penalty and analysis_results:
                        lines_geom, scores_geom, adj_scores, p_info = apply_geometry_penalty(
                            lines_post, scores_post, analysis_results,
                            border_penalty=border_penalty,
                            angle_penalty=angle_penalty,
                            short_isolated_penalty=short_isolated_penalty,
                            angle_penalty_score_upper=angle_penalty_score_upper,
                            angle_penalty_length_upper=angle_penalty_length_upper,
                            border_penalty_length_upper=border_penalty_length_upper,
                            min_adjusted_score=geometry_min_score
                        )
                        
                        geometry_results = {
                            "lines_before": lines_post,
                            "score_before": scores_post,
                            "adjusted_scores": adj_scores,
                            "penalty_info": p_info
                        }
                        
                        # 统计被删除的类型
                        for p in p_info:
                            if p['removed']:
                                num_removed_by_geom += 1
                                if "border" in p['penalties_applied']: num_rem_border += 1
                                if "angle" in p['penalties_applied']: num_rem_angle += 1
                                if "short_isolated" in p['penalties_applied']: num_rem_short_iso += 1
                        
                        # 更新最终结果
                        lines_post = lines_geom
                        scores_post = scores_geom # 保持原始分数用于可视化

                    # 统计与保存分析结果
                    if analysis_results and save_line_analysis:
                        num_short_and_isolated = sum(1 for item in analysis_results if item["is_short_and_isolated"])
                        num_angle_outlier = sum(1 for item in analysis_results if item["is_angle_outlier"])
                        num_near_border = sum(1 for item in analysis_results if item["is_near_image_border"])
                        
                        from roofmapnet.line_analysis import estimate_dominant_angles
                        dom_bins = estimate_dominant_angles(lines_post, scores_post)
                        dominant_angles = [float(b["angle_center"]) for b in dom_bins[:3]]
                        
                        analysis_json_path = str(analysis_dir / f"{image_name_stem}_line_analysis.json")
                        analysis_csv_path = str(analysis_dir / f"{image_name_stem}_line_analysis.csv")
                        
                        with open(analysis_json_path, 'w', encoding='utf-8') as f:
                            json.dump(analysis_results, f, indent=4)
                            
                        with open(analysis_csv_path, 'w', newline='', encoding='utf-8') as f:
                            if len(analysis_results) > 0:
                                writer = csv.DictWriter(f, fieldnames=analysis_results[0].keys())
                                writer.writeheader()
                                writer.writerows(analysis_results)

                preds_post = {
                    "lines": lines_post,
                    "score": scores_post
                }
                
                # 保存 NPZ (包含原始和后处理)
                save_prediction_npz(preds_raw, preds_post, meta, npz_path, curr_post_params, stats, geometry_results)
                
                vis_path = ""
                if plot:
                    vis_path = vis_dir / f"{image_name_stem}.png"
                    plot_results(
                        meta["image_path"],
                        lines_post,
                        scores_post,
                        vis_path,
                        threshold=0.0, # 已经在后处理中过滤过了
                        title=f"{image_name_stem} (post, n={len(lines_post)})"
                    )
                
                summary_item = {
                    "image_path": meta["image_path"],
                    "image_name": meta["image_name"],
                    "npz_path": str(npz_path),
                    "vis_path": str(vis_path) if plot else "",
                    "num_lines_raw": stats["num_raw"],
                    "num_lines_after_score": stats["num_after_score"],
                    "num_after_mask": stats["num_after_mask"],
                    "num_after_topology": stats["num_after_topology"],
                    "num_lines_final": len(lines_post),
                    "score_thresh": score_thresh,
                    "min_line_length": min_line_length,
                    "nms_dist_thresh": nms_dist_thresh,
                    "mask_path": mask_path_str,
                    "mask_exists": mask_exists
                }
                
                if save_line_analysis or use_geometry_penalty:
                    summary_item.update({
                        "use_geometry_penalty": use_geometry_penalty,
                        "num_before_geometry": num_before_geometry,
                        "num_after_geometry": len(lines_post),
                        "num_removed_by_geometry": num_removed_by_geom,
                        "num_removed_border": num_rem_border,
                        "num_removed_angle": num_rem_angle,
                        "num_removed_short_isolated": num_rem_short_iso,
                        "dominant_angles": dominant_angles
                    })
                    if save_line_analysis:
                        summary_item.update({
                            "analysis_json_path": analysis_json_path,
                            "analysis_csv_path": analysis_csv_path
                        })
                    
                summary_list.append(summary_item)
                print(f"Processed {meta['image_name']}: raw={stats['num_raw']}, score_filt={stats['num_after_score']}, final={len(lines_post)}")

    summary_path = output_dir / "run_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary_list, f, indent=4, ensure_ascii=False)
    
    return summary_path
