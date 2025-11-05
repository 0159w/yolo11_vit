"""
修复版调试脚本 - 专门用于定位通道不匹配问题
从 ultralytics/cfg/models/11/yolo11-vit.yaml 加载模型
"""

import torch
import torch.nn as nn
from ultralytics.nn.tasks import DetectionModel, parse_model
import yaml
import os
from copy import deepcopy


class SimpleDebugModel(nn.Module):
    """简化的调试模型"""

    def __init__(self, yaml_path):
        super().__init__()

        # 从指定路径加载配置
        full_yaml_path = os.path.join("ultralytics", "cfg", "models", "11", "yolo11-vit.yaml")
        print(f"加载模型配置: {full_yaml_path}")

        if not os.path.exists(full_yaml_path):
            # 如果完整路径不存在，尝试相对路径
            print(f"完整路径不存在，尝试直接使用: {yaml_path}")
            full_yaml_path = yaml_path

        # 加载配置
        with open(full_yaml_path, 'r', encoding='utf-8') as f:
            self.cfg = yaml.safe_load(f)

        print(f"✅ 配置文件加载成功")
        print(f"模型类别数: {self.cfg.get('nc', '未指定')}")

        # 解析模型
        print("开始解析模型结构...")
        self.model, self.save = parse_model(deepcopy(self.cfg), ch=3, verbose=True)
        print(f"✅ 模型解析完成，共 {len(self.model)} 层")

    def get_tensor_shape(self, x):
        """安全获取张量形状，处理列表和单个张量"""
        if isinstance(x, torch.Tensor):
            return str(x.shape)
        elif isinstance(x, (list, tuple)):
            shapes = []
            for item in x:
                if hasattr(item, 'shape'):
                    shapes.append(str(item.shape))
                else:
                    shapes.append(str(type(item)))
            return shapes
        else:
            return str(type(x))

    def forward(self, x):
        print("\n" + "=" * 60)
        print("开始快速调试 - 逐层前向传播")
        print("=" * 60)
        y = []

        for i, m in enumerate(self.model):
            print(f"\n[{i:2d}] {m.type}:")

            # 处理输入
            if m.f != -1:
                if isinstance(m.f, int):
                    x_in = y[m.f]
                    print(f"   └─ 输入来自层 {m.f}: {self.get_tensor_shape(x_in)}")
                else:
                    x_in = [x if j == -1 else y[j] for j in m.f]
                    print(f"   └─ 输入来自多层 {m.f}: {self.get_tensor_shape(x_in)}")
            else:
                x_in = x
                print(f"   └─ 输入: {self.get_tensor_shape(x_in)}")

            # 打印模块详细信息
            if hasattr(m, 'np'):
                print(f"   └─ 参数数量: {m.np:,}")

            # 特殊处理需要关注的模块
            if any(module_type in m.type for module_type in
                   ['Conv', 'ASPP', 'C2f', 'CBAM', 'MobileViT', 'SelectIndex']):
                print(f"   ⚠️ 重点关注模块")

                # 打印卷积层详细信息
                conv_layers = []
                for name, module in m.named_modules():
                    if isinstance(module, nn.Conv2d):
                        conv_layers.append(f"{name}: in={module.in_channels}, out={module.out_channels}, "
                                           f"kern={module.kernel_size}, stride={module.stride}")

                if conv_layers:
                    print(f"   └─ 卷积层信息:")
                    for conv_info in conv_layers:
                        print(f"      {conv_info}")

            try:
                # 执行前向传播
                print(f"   → 执行前向传播...")
                x_out = m(x_in)

                print(f"   ✅ 输出: {self.get_tensor_shape(x_out)}")

                y.append(x_out if m.i in self.save else None)
                x = x_out

            except Exception as e:
                print(f"   ❌ 错误: {e}")
                print(f"   模块详情: {m}")

                # 打印更详细的错误信息
                print(f"   错误类型: {type(e).__name__}")

                # 打印卷积层详细信息用于调试
                print(f"   模块中的卷积层:")
                for name, module in m.named_modules():
                    if isinstance(module, nn.Conv2d):
                        print(f"     - '{name}': in_channels={module.in_channels}, out_channels={module.out_channels}, "
                              f"kernel_size={module.kernel_size}")

                # 打印输入形状信息
                print(f"   输入信息:")
                if isinstance(x_in, torch.Tensor):
                    print(f"     - 单个张量: {x_in.shape} (通道数: {x_in.shape[1]})")
                elif isinstance(x_in, (list, tuple)):
                    print(f"     - 包含 {len(x_in)} 个元素:")
                    for j, item in enumerate(x_in):
                        if hasattr(item, 'shape'):
                            print(f"       [{j}]: {item.shape} (通道数: {item.shape[1]})")
                        else:
                            print(f"       [{j}]: {type(item)}")

                raise e

        return x


def main():
    # 指定模型配置文件路径
    yaml_path = "ultralytics/cfg/models/11/yolo11-vit.yaml"

    print("快速调试 - 定位通道不匹配问题")
    print("从 ultralytics/cfg/models/11/yolo11-vit.yaml 加载模型")
    print("=" * 60)

    try:
        model = SimpleDebugModel(yaml_path)
        dummy_input = torch.randn(1, 3, 320, 320)

        print(f"\n测试输入形状: {dummy_input.shape}")
        print("开始前向传播测试...")

        with torch.no_grad():
            output = model(dummy_input)
            print(f"\n🎉 调试完成! 模型前向传播成功!")

    except Exception as e:
        print(f"\n💥 调试失败!")
        print(f"错误信息: {e}")
        print("\n详细错误追踪:")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()