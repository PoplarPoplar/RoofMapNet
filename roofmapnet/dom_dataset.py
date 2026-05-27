import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from skimage import io, transform
from roofmapnet.config import M

class DomPatchDataset(Dataset):
    def __init__(self, image_dir):
        self.image_dir = Path(image_dir)
        # 支持 .png, .jpg, .jpeg, .tif, .tiff (忽略大小写)
        extensions = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff',
                      '*.PNG', '*.JPG', '*.JPEG', '*.TIF', '*.TIFF']
        self.filelist = []
        for ext in extensions:
            self.filelist.extend(list(self.image_dir.glob(ext)))
        self.filelist.sort()
        print(f"Loaded {len(self.filelist)} images from {image_dir}")

    def __len__(self):
        return len(self.filelist)

    def __getitem__(self, idx):
        image_path = self.filelist[idx]
        image_name = image_path.name
        
        # 读取图片，确保为 RGB 3通道
        try:
            image = io.imread(str(image_path)).astype(float)
        except Exception as e:
            print(f"Error reading {image_path}: {e}")
            # 返回全黑图片作为占位，避免整个 batch 崩溃
            image = np.zeros((512, 512, 3), dtype=float)
            
        if image.ndim == 2: # 灰度图转 RGB
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] > 3: # 丢弃 Alpha 通道等
            image = image[:, :, :3]
        
        h, w = image.shape[:2]
        resized = False
        if h != 512 or w != 512:
            image = transform.resize(image, (512, 512), preserve_range=True)
            resized = True
        
        original_h, original_w = h, w
        input_h, input_w = 512, 512
        
        # 归一化方式与 WireframeDataset 保持一致
        image = (image - M.image.mean) / M.image.stddev
        image = np.rollaxis(image, 2).copy()
        
        meta = {
            "image_path": str(image_path),
            "image_name": image_name,
            "iname": str(image_path), # 保持和 WireframeDataset 字段一致性
            "original_height": original_h,
            "original_width": original_w,
            "input_height": input_h,
            "input_width": input_w,
            "resized": resized
        }
        
        return torch.from_numpy(image).float(), meta, {}
