import os
import sys
from pathlib import Path
import torch
import torchvision.transforms as T
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT))

from C_ExtractVideosFeatures.dinov2.models.vision_transformer import vit_base

# -------------------------- 配置区 --------------------------
WEIGHT_PATH = r"dinov2_vitb14_pretrain.pth"
NPY_DIR = r"E:\HxgVideos\Slices"
SAVE_DIR = r"E:\HxgVideos\test"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ------------------------------------------------------------

# 加载模型
model = vit_base(patch_size=14, img_size=518, block_chunks=0)
state_dict = torch.load(WEIGHT_PATH, map_location="cpu")
new_state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
model.load_state_dict(new_state_dict, strict=False)
model = model.to(DEVICE).eval()
print(f"✅ 模型加载完成")

# DINOv2预处理
transform = T.Compose([
    T.Resize(518),
    T.CenterCrop(518),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

roots = []
npys = []
features = []

for root, dirs, files in os.walk(NPY_DIR):
    for file in files:
        if file.endswith(".npy"):
            npys.append(os.path.join(root, file))
            features.append(os.path.join(root.replace("Slices", r"PredictVMAF-1\Features"),
                                         file.replace(".npy", ".pt")))

print(f"一共找到 {len(npys)} 个npy切片\n")

with torch.no_grad():
    for i in range(len(npys)):
        # npy shape: (H, W, 3), uint8
        arr = np.load(npys[i])
        # 转tensor + 通道置换 HWC -> CHW + 归一到0~1
        img_tensor = torch.from_numpy(arr).permute(2,0,1).float() / 255.0
        img_tensor = transform(img_tensor.unsqueeze(0)).to(DEVICE)

        feat_out = model.forward_features(img_tensor)
        cls_token = feat_out["x_norm_clstoken"].cpu()

        Path(features[i]).parent.mkdir(parents=True, exist_ok=True)
        torch.save(cls_token, features[i])
        print(f"已保存: {features[i]} | cls shape: {cls_token.shape}")

print("\n🎉 特征提取全部完成")
