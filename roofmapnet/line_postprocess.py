import numpy as np
from skimage import transform

def filter_lines_by_mask(
    lines,
    scores,
    mask,
    min_mask_ratio=0.6,
    max_outside_ratio=0.4,
    num_samples=32
):
    """
    基于 Mask 过滤线段。
    
    参数:
        lines: [N, 2, 2], 顺序 [y, x]
        scores: [N]
        mask: 二值 Mask 图像
        min_mask_ratio: 至少在 Mask 内的比例
        max_outside_ratio: 至多在 Mask 外的比例
        num_samples: 每条线段采样点数
        
    返回:
        filtered_lines, filtered_scores, mask_ratios
    """
    if len(lines) == 0:
        return lines, scores, np.array([])
        
    if mask is None:
        return lines, scores, np.ones(len(lines))
        
    # 处理彩色 mask，确保转为二值 (0 或 1)
    if mask.ndim == 3:
        mask = np.mean(mask, axis=2)
    
    # 假设 mask 是 0-255，转为布尔型；如果已经是 0-1 的 float 也兼容
    if mask.dtype != bool:
        threshold = 0.5 if mask.max() <= 1.0 else 127
        mask = mask > threshold
        
    # Resize mask to 128x128 to match the line coordinates scale
    mask = transform.resize(mask, (128, 128), order=0, preserve_range=True, anti_aliasing=False)
    mask = mask > 0
        
    mh, mw = mask.shape
    
    mask_ratios = []
    keep_indices = []
    
    # 构建采样参数 t = [0, 1]
    t = np.linspace(0, 1, num_samples)[:, None] # [num_samples, 1]
    
    for i, line in enumerate(lines):
        # line: [[y1, x1], [y2, x2]]
        p1 = line[0]
        p2 = line[1]
        
        # 沿线段采样: [num_samples, 2]
        pts = p1 + t * (p2 - p1)
        pts_y = np.clip(np.round(pts[:, 0]).astype(int), 0, mh - 1)
        pts_x = np.clip(np.round(pts[:, 1]).astype(int), 0, mw - 1)
        
        # 统计在 mask 内的点数
        inside_count = np.sum(mask[pts_y, pts_x])
        ratio = inside_count / num_samples
        mask_ratios.append(ratio)
        
        if ratio >= min_mask_ratio:
            keep_indices.append(i)
            
    if not keep_indices:
        return np.zeros((0, 2, 2), dtype=lines.dtype), np.zeros(0, dtype=scores.dtype), np.zeros(0)
            
    filtered_lines = lines[keep_indices]
    filtered_scores = scores[keep_indices]
    mask_ratios = np.array(mask_ratios)[keep_indices]
    
    return filtered_lines, filtered_scores, mask_ratios


def filter_isolated_lines(
    lines,
    scores,
    endpoint_snap_dist=6.0,
    min_length_for_isolated=25.0
):
    """
    过滤短且孤立的线段。
    如果一条线段的两个端点距离其他所有线段的端点都大于 endpoint_snap_dist，且其长度小于 min_length_for_isolated，则删除。
    
    参数:
        lines: [N, 2, 2], 顺序 [y, x]
        scores: [N]
        endpoint_snap_dist: 端点捕捉容忍距离
        min_length_for_isolated: 孤立线段的最小保留长度
    """
    N = len(lines)
    if N < 2:
        return lines, scores
        
    keep = []
    
    # 预先计算所有端点并提取出来，方便距离计算
    # endpoints shape: [N, 2, 2] -> [2*N, 2]
    all_endpoints = lines.reshape(-1, 2)
    
    for i in range(N):
        curr_line = lines[i]
        curr_len = np.sqrt(np.sum((curr_line[0] - curr_line[1])**2))
        
        # 如果足够长，肯定是保留的（比如独立的主屋脊）
        if curr_len >= min_length_for_isolated:
            keep.append(i)
            continue
            
        # 否则，检查是否孤立
        p1 = curr_line[0]
        p2 = curr_line[1]
        
        # 构造其他所有端点的列表，排除当前线段的两个端点
        mask_idx = np.ones(2*N, dtype=bool)
        mask_idx[2*i] = False
        mask_idx[2*i+1] = False
        other_endpoints = all_endpoints[mask_idx]
        
        # 计算距离
        d1 = np.sqrt(np.sum((other_endpoints - p1)**2, axis=1))
        d2 = np.sqrt(np.sum((other_endpoints - p2)**2, axis=1))
        
        min_d1 = np.min(d1) if len(d1) > 0 else np.inf
        min_d2 = np.min(d2) if len(d2) > 0 else np.inf
        
        # 判断是否两端都孤立
        is_isolated = min_d1 > endpoint_snap_dist and min_d2 > endpoint_snap_dist
        
        if not is_isolated:
            keep.append(i)
            
    if not keep:
        return np.zeros((0, 2, 2), dtype=lines.dtype), np.zeros(0, dtype=scores.dtype)
            
    filtered_lines = lines[keep]
    filtered_scores = scores[keep]
    
    return filtered_lines, filtered_scores


def postprocess_lines(
    lines,
    scores,
    score_thresh=0.2,
    min_line_length=8.0,
    nms_dist_thresh=4.0,
    max_lines=None,
    mask=None,
    use_mask=False,
    min_mask_ratio=0.6,
    max_outside_ratio=0.4,
    endpoint_snap_dist=6.0,
    min_length_for_isolated=25.0,
    use_topology_filter=True
):
    """
    完整线段后处理流水线。
    包含：置信度、长度、NMS去重、Mask约束、拓扑隔离过滤。
    """
    num_initial = len(lines)
    stats = {
        "num_raw": num_initial,
        "num_after_score": num_initial,
        "num_after_length": num_initial,
        "num_after_nms": num_initial,
        "num_after_mask": num_initial,
        "num_after_topology": num_initial,
        "num_final": num_initial
    }

    def _update_stats_and_return(lines, scores):
        stats["num_final"] = len(lines)
        return lines, scores, stats
        
    if len(lines) == 0:
        return _update_stats_and_return(lines, scores)

    # 1. 置信度过滤
    mask_score = scores >= score_thresh
    lines = lines[mask_score]
    scores = scores[mask_score]
    stats["num_after_score"] = len(lines)
    
    if len(lines) == 0:
        stats["num_after_length"] = 0
        stats["num_after_nms"] = 0
        stats["num_after_mask"] = 0
        stats["num_after_topology"] = 0
        return _update_stats_and_return(lines, scores)

    # 2. 长度过滤
    dy = lines[:, 0, 0] - lines[:, 1, 0]
    dx = lines[:, 0, 1] - lines[:, 1, 1]
    lengths = np.sqrt(dy**2 + dx**2)
    mask_len = lengths >= min_line_length
    lines = lines[mask_len]
    scores = scores[mask_len]
    stats["num_after_length"] = len(lines)
    
    if len(lines) == 0:
        stats["num_after_nms"] = 0
        stats["num_after_mask"] = 0
        stats["num_after_topology"] = 0
        return _update_stats_and_return(lines, scores)

    # 3. 简单线段 NMS
    norm_lines = []
    for l in lines:
        p1, p2 = l[0], l[1]
        if p1[0] > p2[0] or (p1[0] == p2[0] and p1[1] > p2[1]):
            norm_lines.append([p2, p1])
        else:
            norm_lines.append([p1, p2])
    norm_lines = np.array(norm_lines)

    idx = np.argsort(scores)[::-1]
    norm_lines = norm_lines[idx]
    scores = scores[idx]
    
    keep = []
    skipped = np.zeros(len(scores), dtype=bool)
    
    for i in range(len(scores)):
        if skipped[i]: continue
        keep.append(i)
        
        curr_p1 = norm_lines[i, 0]
        curr_p2 = norm_lines[i, 1]
        
        rem_idx = np.where(~skipped[i+1:])[0] + i + 1
        if len(rem_idx) == 0: continue
            
        rem_p1 = norm_lines[rem_idx, 0]
        rem_p2 = norm_lines[rem_idx, 1]
        
        d1 = np.sqrt(np.sum((rem_p1 - curr_p1)**2, axis=1))
        d2 = np.sqrt(np.sum((rem_p2 - curr_p2)**2, axis=1))
        
        is_duplicate = (d1 + d2) / 2.0 < nms_dist_thresh
        duplicate_indices = rem_idx[is_duplicate]
        skipped[duplicate_indices] = True

    lines = norm_lines[keep]
    scores = scores[keep]
    stats["num_after_nms"] = len(lines)
    
    if len(lines) == 0:
        stats["num_after_mask"] = 0
        stats["num_after_topology"] = 0
        return _update_stats_and_return(lines, scores)

    # 4. Mask 过滤
    if use_mask and mask is not None:
        lines, scores, _ = filter_lines_by_mask(
            lines, scores, mask, 
            min_mask_ratio=min_mask_ratio,
            max_outside_ratio=max_outside_ratio
        )
    stats["num_after_mask"] = len(lines)
    
    if len(lines) == 0:
        stats["num_after_topology"] = 0
        return _update_stats_and_return(lines, scores)

    # 5. 拓扑隔离过滤
    if use_topology_filter:
        lines, scores = filter_isolated_lines(
            lines, scores,
            endpoint_snap_dist=endpoint_snap_dist,
            min_length_for_isolated=min_length_for_isolated
        )
    stats["num_after_topology"] = len(lines)

    # 6. 最大数量限制
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        scores = scores[:max_lines]
        
    return _update_stats_and_return(lines, scores)


def apply_geometry_penalty(
    lines,
    scores,
    analysis,
    border_penalty=0.10,
    angle_penalty=0.15,
    short_isolated_penalty=0.20,
    angle_penalty_score_upper=0.65,
    angle_penalty_length_upper=35.0,
    border_penalty_length_upper=40.0,
    min_adjusted_score=0.2
):
    """
    几何软过滤 / 几何重评分逻辑
    
    参数:
        lines: [N, 2, 2], 顺序 [y, x]
        scores: [N]
        analysis: analyze_lines 输出的 list[dict]，必须与 lines 一一对应
        
    返回:
        filtered_lines, filtered_scores, adjusted_scores, penalty_info
    """
    if len(lines) == 0:
        return lines, scores, np.array([]), []
        
    adjusted_scores = np.copy(scores).astype(float)
    penalty_info = []
    
    keep_indices = []
    
    for i in range(len(lines)):
        item = analysis[i]
        line_id = item['line_id']
        original_score = float(scores[i])
        curr_score = original_score
        penalties = []
        
        # 1. 边界惩罚
        if item.get("is_near_image_border") and item['length'] < border_penalty_length_upper:
            curr_score -= border_penalty
            penalties.append("border")
            
        # 2. 方向异常惩罚
        if item.get("is_angle_outlier"):
            if original_score < angle_penalty_score_upper or item['length'] < angle_penalty_length_upper:
                curr_score -= angle_penalty
                penalties.append("angle")
                
        # 3. 短孤立惩罚
        if item.get("is_short_and_isolated"):
            curr_score -= short_isolated_penalty
            penalties.append("short_isolated")
            
        curr_score = max(0.0, curr_score)
        adjusted_scores[i] = curr_score
        
        removed = curr_score < min_adjusted_score
        
        penalty_info.append({
            "line_id": line_id,
            "original_score": original_score,
            "adjusted_score": curr_score,
            "penalties_applied": penalties,
            "removed": removed
        })
        
        if not removed:
            keep_indices.append(i)
            
    filtered_lines = lines[keep_indices]
    filtered_scores = scores[keep_indices] # 保持原始分数
    filtered_adjusted = adjusted_scores[keep_indices]
    
    return filtered_lines, filtered_scores, filtered_adjusted, penalty_info
