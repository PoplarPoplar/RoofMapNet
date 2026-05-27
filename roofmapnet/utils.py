import math
import os.path as osp
import multiprocessing
from timeit import default_timer as timer

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class benchmark(object):
    def __init__(self, msg, enable=True, fmt="%0.3g"):
        self.msg = msg
        self.fmt = fmt
        self.enable = enable

    def __enter__(self):
        if self.enable:
            self.start = timer()
        return self

    def __exit__(self, *args):
        if self.enable:
            t = timer() - self.start
            print(("%s : " + self.fmt + " seconds") % (self.msg, t))
            self.time = t


def quiver(x, y, ax):
    ax.set_xlim(0, x.shape[1])
    ax.set_ylim(x.shape[0], 0)
    ax.quiver(
        x,
        y,
        units="xy",
        angles="xy",
        scale_units="xy",
        scale=1,
        minlength=0.01,
        width=0.1,
        color="b",
    )


def recursive_to(input, device):
    if isinstance(input, torch.Tensor):
        return input.to(device)
    if isinstance(input, dict):
        for name in input:
            if isinstance(input[name], torch.Tensor):
                input[name] = input[name].to(device)
        return input
    if isinstance(input, list):
        for i, item in enumerate(input):
            input[i] = recursive_to(item, device)
        return input
    assert False


def np_softmax(x, axis=0):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=axis, keepdims=True)


def argsort2d(arr):
    return np.dstack(np.unravel_index(np.argsort(arr.ravel()), arr.shape))[0]


def __parallel_handle(f, q_in, q_out):
    while True:
        i, x = q_in.get()
        if i is None:
            break
        q_out.put((i, f(x)))


def parmap(f, X, nprocs=multiprocessing.cpu_count(), progress_bar=lambda x: x):
    if nprocs == 0:
        nprocs = multiprocessing.cpu_count()
    q_in = multiprocessing.Queue(1)
    q_out = multiprocessing.Queue()

    proc = [
        multiprocessing.Process(target=__parallel_handle, args=(f, q_in, q_out))
        for _ in range(nprocs)
    ]
    for p in proc:
        p.daemon = True
        p.start()

    try:
        sent = [q_in.put((i, x)) for i, x in enumerate(X)]
        [q_in.put((None, None)) for _ in range(nprocs)]
        res = [q_out.get() for _ in progress_bar(range(len(sent)))]
        [p.join() for p in proc]
    except KeyboardInterrupt:
        q_in.close()
        q_out.close()
        raise
    return [x for i, x in sorted(res)]


def plot_results(image_path, lines, scores, output_path, threshold=0.1, title=None):
    """可视化预测结果并保存图片，自动处理坐标缩放"""
    from pathlib import Path
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    image = plt.imread(str(image_path))
    h, w = image.shape[:2]
    # 计算缩放比例：模型是在 128x128 的特征图上进行预测的
    scale_y = h / 128.0
    scale_x = w / 128.0
    
    plt.figure(figsize=(8, 8))
    plt.imshow(image)
    if title:
        plt.title(title)
    
    # 过滤低置信度的线条
    mask = scores > threshold
    filtered_lines = lines[mask]
    
    for line in filtered_lines:
        # line 为 [[y1, x1], [y2, x2]]
        # 修正逻辑：line[0, 0] 是 y, line[0, 1] 是 x
        plt.plot(
            [line[0, 1] * scale_x, line[1, 1] * scale_x], 
            [line[0, 0] * scale_y, line[1, 0] * scale_y], 
            'r-', linewidth=2, alpha=0.7
        )
        
    plt.axis('off')
    plt.savefig(str(output_path), bbox_inches='tight', pad_inches=0, dpi=150)
    plt.close()
    
    if not output_path.exists():
        raise RuntimeError(f"Failed to save visualization at {output_path}")

def plot_results_with_line_ids(
    image_path,
    lines,
    scores,
    output_path,
    threshold=0.0,
    line_analysis=None,
    show_line_ids=True,
    show_scores=True
):
    """可视化预测结果，并在每条线旁边标注 ID 和详细调试信息"""
    from pathlib import Path
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    image = plt.imread(str(image_path))
    h, w = image.shape[:2]
    scale_y = h / 128.0
    scale_x = w / 128.0
    
    plt.figure(figsize=(12, 12))
    plt.imshow(image)
    
    # 将 analysis 结果转为以 line_id 为键的字典，方便查找
    analysis_dict = {}
    if line_analysis:
        analysis_dict = {item['line_id']: item for item in line_analysis}
    
    if len(lines) > 0:
        for i, (line, score) in enumerate(zip(lines, scores)):
            if score < threshold:
                continue
                
            y1, x1 = line[0, 0] * scale_y, line[0, 1] * scale_x
            y2, x2 = line[1, 0] * scale_y, line[1, 1] * scale_x
            mid_y, mid_x = (y1 + y2) / 2.0, (x1 + x2) / 2.0
            
            # 绘制线段
            plt.plot([x1, x2], [y1, y2], 'r-', linewidth=2, alpha=0.8)
            
            # 准备标注文本
            labels = []
            if show_line_ids:
                labels.append(f"ID:{i}")
            if show_scores:
                labels.append(f"S:{score:.2f}")
                
            # 增加几何异常标记
            if i in analysis_dict:
                item = analysis_dict[i]
                tags = []
                if item.get("is_short_and_isolated"): tags.append("ISO")
                if item.get("is_angle_outlier"): tags.append("ANG")
                if item.get("is_near_image_border"): tags.append("BRD")
                if tags:
                    labels.append("[" + ",".join(tags) + "]")
                    
            text = " ".join(labels)
            plt.text(mid_x, mid_y, text, color='yellow', fontsize=8, 
                     bbox=dict(facecolor='black', alpha=0.5, pad=0.1, edgecolor='none'))
        
    plt.axis('off')
    plt.savefig(str(output_path), bbox_inches='tight', pad_inches=0, dpi=200)
    plt.close()
    
    if not output_path.exists():
        raise RuntimeError(f"Failed to save debug visualization at {output_path}")
