import sys
import os
import torch

sys.path.append(os.path.dirname(__file__))

print("=== 测试完整的 YOLO11-MobileViT 模型 ===")


def test_model_loading():
    """测试模型加载和初始化"""
    try:
        from ultralytics import YOLO

        print("1. 加载模型配置...")
        model = YOLO("yolo11-vit.yaml")
        print("✓ 模型创建成功")

        # 安全地访问属性
        if hasattr(model, 'names'):
            print(f"   类别名称: {model.names}")
            print(f"   类别数量: {len(model.names)}")
        elif hasattr(model.model, 'names'):
            print(f"   类别名称: {model.model.names}")
            print(f"   类别数量: {len(model.model.names)}")
        elif hasattr(model.model, 'model') and hasattr(model.model.model, 'names'):
            print(f"   类别名称: {model.model.model.names}")
            print(f"   类别数量: {len(model.model.model.names)}")
        else:
            print("   ℹ️ 无法直接访问类别信息")

        # 打印模型基本信息
        param_count = sum(p.numel() for p in model.model.parameters())
        print(f"   模型参数数量: {param_count:,}")

        return model

    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_forward_pass(model):
    """测试前向传播"""
    print("\n2. 测试前向传播...")
    try:
        # 使用较小的输入尺寸进行测试
        x = torch.randn(1, 3, 320, 320)  # 使用320x320减少内存使用
        print(f"   输入形状: {x.shape}")

        with torch.no_grad():
            results = model(x)

        print("✓ 前向传播成功")

        # 检查输出
        if hasattr(results, 'boxes'):
            print(f"   检测到 {len(results.boxes)} 个边界框")
        elif isinstance(results, (list, tuple)):
            print(f"   输出包含 {len(results)} 个元素")
            for i, r in enumerate(results):
                if hasattr(r, 'shape'):
                    print(f"     输出 {i}: {r.shape}")
                else:
                    print(f"     输出 {i}: {type(r)}")
        else:
            print(f"   输出类型: {type(results)}")
            if hasattr(results, 'shape'):
                print(f"   输出形状: {results.shape}")

        return True

    except Exception as e:
        print(f"❌ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_structure(model):
    """测试模型结构"""
    print("\n3. 分析模型结构...")
    try:
        # 打印模型类型
        print(f"   模型类型: {type(model).__name__}")
        print(f"   内部模型类型: {type(model.model).__name__}")

        # 尝试访问内部结构
        if hasattr(model.model, 'model'):
            inner_model = model.model.model
            print(f"   最内部模型类型: {type(inner_model).__name__}")

            # 打印前几层结构
            print("   模型层结构 (前10层):")
            for i, (name, module) in enumerate(list(inner_model.named_children())[:10]):
                print(f"     {i:2d}: {name:20} - {type(module).__name__}")

        # 检查 Detect 层
        detect_layers = []
        for name, module in model.model.named_modules():
            if 'Detect' in type(module).__name__:
                detect_layers.append((name, module))

        print(f"   检测到 {len(detect_layers)} 个 Detect 层")
        for name, layer in detect_layers:
            print(f"     - {name}")

        return True

    except Exception as e:
        print(f"❌ 结构分析失败: {e}")
        return False


def test_training_compatibility(model):
    """测试训练兼容性"""
    print("\n4. 测试训练兼容性...")
    try:
        # 检查模型是否处于训练模式
        print(f"   模型模式: {'训练' if model.model.training else '推理'}")

        # 检查是否有损失函数
        if hasattr(model.model, 'criterion'):
            print("   ✓ 检测到损失函数")
        else:
            print("   ℹ️ 未检测到损失函数（训练时会自动初始化）")

        # 检查是否可以切换到训练模式
        model.model.train()
        print("   ✓ 可以切换到训练模式")

        model.model.eval()
        print("   ✓ 可以切换到推理模式")

        return True

    except Exception as e:
        print(f"❌ 训练兼容性测试失败: {e}")
        return False


def main():
    print("开始完整模型测试...")

    # 1. 测试模型加载
    model = test_model_loading()
    if model is None:
        return

    # 2. 测试模型结构
    if not test_model_structure(model):
        return

    # 3. 测试前向传播
    if not test_forward_pass(model):
        return

    # 4. 测试训练兼容性
    if not test_training_compatibility(model):
        return

    print("\n" + "=" * 50)
    print("🎉 完整模型测试通过！")
    print("模型可以正常加载和前向传播")
    print("可以开始训练了！")
    print("=" * 50)


if __name__ == "__main__":
    main()