"""
    定义 MobileViT 网络结构
    支持离线加载 HuggingFace 预训练权重
"""

from pathlib import Path
import torch.nn as nn
import os
from transformers import MobileViTModel, MobileViTConfig


class MobileViTBackbone(nn.Module):
    """
    MobileViT 主干网络
    - 支持预训练权重（离线加载）
    - 输出特征层 P3, P4, P5
    """

    def __init__(self, model_name="apple/mobilevit-small", pretrained=True):
        super(MobileViTBackbone, self).__init__()
        # 推断当前项目根路径下的模型缓存目录
        self.model_root = os.path.join(Path(__file__).resolve().parents[3], "mobilemodel")
        self.model_name = model_name

        # ===== 指定本地缓存路径 =====
        # 请确认该路径下存在 config.json 和 pytorch_model.bin
        local_model_dir = os.path.join(
            self.model_root,
            "models--apple--mobilevit-small",
            "snapshots",
            "6c8612545dc98676d27bc518fa521d9e9af23e34"
        )

        # ===== 加载模型 =====
        if pretrained:
            # 优先使用本地目录
            if os.path.exists(os.path.join(local_model_dir, "config.json")):
                print(f"🔹 [INFO] 使用离线 MobileViT 权重: {local_model_dir}")
                self.model = MobileViTModel.from_pretrained(local_model_dir)
            else:
                print(f"⚠️ 未找到离线文件，尝试在线加载 {self.model_name}")
                self.model = MobileViTModel.from_pretrained(self.model_name, cache_dir=self.model_root)
        else:
            print("ℹ️ 使用未预训练的 MobileViT 配置初始化")
            config = MobileViTConfig.from_pretrained(local_model_dir)
            self.model = MobileViTModel(config)

        # ===== 主干结构提取 =====
        self.conv_stem = self.model.conv_stem
        self.encoder = self.model.encoder.layer

        # ===== 通道调整 =====
        self.out_channels = [96, 128, 160]
        self.conv3 = nn.Sequential(
            nn.Conv2d(96, 256, 1, 1, 0),
            nn.BatchNorm2d(256),
            nn.SiLU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 512, 1, 1, 0),
            nn.BatchNorm2d(512),
            nn.SiLU(),
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(160, 1024, 1, 1, 0),
            nn.BatchNorm2d(1024),
            nn.SiLU(),
        )

    def forward(self, x):
        """前向传播：输出 P3, P4, P5 三层特征图"""
        x = self.conv_stem(x)
        x = self.encoder[0](x)
        x = self.encoder[1](x)
        x = self.encoder[2](x)
        p3 = x
        x = self.encoder[3](x)
        p4 = x
        x = self.encoder[4](x)
        p5 = x

        # 通道映射
        p3 = self.conv3(p3)
        p4 = self.conv4(p4)
        p5 = self.conv5(p5)
        return [p3, p4, p5]
