import math
import numpy as np

def line_length(line):
    """计算线段长度
    line: [[y1, x1], [y2, x2]]
    """
    dy = line[0][0] - line[1][0]
    dx = line[0][1] - line[1][1]
    return math.sqrt(dy**2 + dx**2)

def line_angle_deg(line):
    """计算线段方向角 (0 到 180 度)
    line: [[y1, x1], [y2, x2]]
    """
    dy = line[0][0] - line[1][0]
    dx = line[0][1] - line[1][1]
    
    # math.atan2(y, x) 返回 -pi 到 pi
    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad)
    
    # 将角度映射到 0-180 度范围
    angle_deg = angle_deg % 180.0
    if angle_deg < 0:
        angle_deg += 180.0
        
    return angle_deg

def endpoint_distance(line_a, line_b):
    """计算两条线端点之间的最小距离
    返回 a 的端点到 b 的端点的最小欧式距离
    """
    d1 = math.sqrt((line_a[0][0] - line_b[0][0])**2 + (line_a[0][1] - line_b[0][1])**2)
    d2 = math.sqrt((line_a[0][0] - line_b[1][0])**2 + (line_a[0][1] - line_b[1][1])**2)
    d3 = math.sqrt((line_a[1][0] - line_b[0][0])**2 + (line_a[1][1] - line_b[0][1])**2)
    d4 = math.sqrt((line_a[1][0] - line_b[1][0])**2 + (line_a[1][1] - line_b[1][1])**2)
    return min(d1, d2, d3, d4)

def nearest_endpoint_distances(lines):
    """计算每条线到其他线端点的最近距离"""
    N = len(lines)
    dists = np.full(N, np.inf)
    if N < 2:
        return dists
        
    # [2N, 2]
    all_endpoints = lines.reshape(-1, 2)
    
    for i in range(N):
        p1 = lines[i][0]
        p2 = lines[i][1]
        
        mask = np.ones(2*N, dtype=bool)
        mask[2*i] = False
        mask[2*i+1] = False
        
        other_endpoints = all_endpoints[mask]
        
        d1 = np.sqrt(np.sum((other_endpoints - p1)**2, axis=1))
        d2 = np.sqrt(np.sum((other_endpoints - p2)**2, axis=1))
        
        # 我们关心的是：这条线的任何一个端点，距离其他线段端点的最小值
        min_d = min(np.min(d1), np.min(d2))
        dists[i] = min_d
        
    return dists

def estimate_dominant_angles(lines, scores=None, bin_size=10):
    """统计线段方向直方图，寻找主方向"""
    if len(lines) == 0:
        return []
        
    num_bins = int(180 / bin_size)
    bins = np.zeros(num_bins)
    
    for i, line in enumerate(lines):
        angle = line_angle_deg(line)
        length = line_length(line)
        weight = length
        if scores is not None:
            weight *= scores[i]
            
        bin_idx = int(angle // bin_size) % num_bins
        bins[bin_idx] += weight
        
    # 找到权重较高的几个 bin
    dominant_bins = []
    # 简单找 peaks，这里直接把所有非零的存下来并排序
    for i in range(num_bins):
        if bins[i] > 0:
            dominant_bins.append({
                "angle_center": i * bin_size + bin_size / 2.0,
                "weight": float(bins[i])
            })
            
    dominant_bins.sort(key=lambda x: x["weight"], reverse=True)
    return dominant_bins

def get_dominant_angle_diff(angle, dominant_bins):
    """计算角度与最接近的主方向的差异"""
    if not dominant_bins:
        return 0.0
    
    min_diff = 180.0
    for db in dominant_bins:
        center = db["angle_center"]
        diff = abs(angle - center)
        # 考虑到 0 和 180 是同一个方向
        diff = min(diff, 180.0 - diff)
        if diff < min_diff:
            min_diff = diff
    return min_diff

def check_near_border(line, image_shape, border_dist):
    """检查线段是否靠近图像边界"""
    if image_shape is None:
        return False
        
    h, w = image_shape[:2]
    # line: [[y1, x1], [y2, x2]]
    pts = [line[0], line[1], (line[0] + line[1])/2.0]
    
    for y, x in pts:
        if (y < border_dist or y > h - border_dist or 
            x < border_dist or x > w - border_dist):
            return True
    return False

def analyze_lines(
    lines,
    scores,
    image_shape=None,
    mask=None,
    endpoint_snap_dist=6.0,
    short_length=15.0,
    border_dist=5.0,
    dominant_bin_size=10,
    angle_outlier_thresh=20.0
):
    """分析线段的几何和拓扑属性"""
    results = []
    if len(lines) == 0:
        return results
        
    nearest_dists = nearest_endpoint_distances(lines)
    dominant_bins = estimate_dominant_angles(lines, scores, dominant_bin_size)
    
    # 提取前两个主方向用于对比（假设大部分屋顶呈矩形或有几个明显主轴）
    top_dominant_bins = dominant_bins[:min(2, len(dominant_bins))]
    
    # 同样可以计算 mask_ratio
    from skimage import transform
    mask_ratios = [None] * len(lines)
    if mask is not None:
        if mask.dtype != bool:
            mask = mask > (0.5 if mask.max() <= 1.0 else 127)
        mask = transform.resize(mask, (128, 128), order=0, preserve_range=True, anti_aliasing=False) > 0
        mh, mw = mask.shape
        t = np.linspace(0, 1, 32)[:, None]
        for i, line in enumerate(lines):
            pts = line[0] + t * (line[1] - line[0])
            pts_y = np.clip(np.round(pts[:, 0]).astype(int), 0, mh - 1)
            pts_x = np.clip(np.round(pts[:, 1]).astype(int), 0, mw - 1)
            inside_count = np.sum(mask[pts_y, pts_x])
            mask_ratios[i] = float(inside_count / 32.0)
            
    for i, line in enumerate(lines):
        length = line_length(line)
        angle = line_angle_deg(line)
        near_dist = nearest_dists[i]
        
        is_isolated = bool(near_dist > endpoint_snap_dist)
        is_short = bool(length < short_length)
        is_short_and_isolated = is_isolated and is_short
        
        # 将 128x128 尺度的坐标转换回原图尺度进行边界判断（如果提供了原图尺寸）
        scaled_line = np.copy(line)
        if image_shape is not None:
            h, w = image_shape[:2]
            scaled_line[:, 0] *= (h / 128.0)
            scaled_line[:, 1] *= (w / 128.0)
        is_near_border = check_near_border(scaled_line, image_shape, border_dist)
        
        dom_diff = get_dominant_angle_diff(angle, top_dominant_bins)
        is_angle_outlier = bool(dom_diff > angle_outlier_thresh)
        
        item = {
            "line_id": i,
            "score": float(scores[i]),
            "y1": float(line[0][0]),
            "x1": float(line[0][1]),
            "y2": float(line[1][0]),
            "x2": float(line[1][1]),
            "length": float(length),
            "angle_deg": float(angle),
            "midpoint_y": float((line[0][0] + line[1][0]) / 2.0),
            "midpoint_x": float((line[0][1] + line[1][1]) / 2.0),
            "nearest_endpoint_dist": float(near_dist),
            "is_isolated": is_isolated,
            "is_short": is_short,
            "is_short_and_isolated": is_short_and_isolated,
            "is_near_image_border": is_near_border,
            "dominant_angle_diff": float(dom_diff),
            "is_angle_outlier": is_angle_outlier,
            "mask_ratio": mask_ratios[i]
        }
        results.append(item)
        
    return results
