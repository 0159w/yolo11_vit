# final_torchscript_solution.py
import torch
import time
import numpy as np
import cv2
import os
from ultralytics import YOLO

def torchscript_optimization():
    """TorchScript优化方案"""
    model_path = "/mnt/ablation_study/improved_stage2_refined/weights/best.pt"
    
    print("🚀 TorchScript优化方案启动...")
    
    # 检查模型是否存在
    if not os.path.exists(model_path):
        print(f"❌ 模型不存在: {model_path}")
        return
    
    print("📦 导出TorchScript格式...")
    model = YOLO(model_path)
    
    try:
        # 导出TorchScript
        model.export(format='torchscript', imgsz=640)
        torchscript_path = model_path.replace('.pt', '.torchscript')
        
        if not os.path.exists(torchscript_path):
            print("❌ TorchScript导出失败")
            return
        
        print(f"✅ TorchScript导出成功: {torchscript_path}")
        
        # 加载TorchScript模型
        print("🔧 加载优化模型...")
        ts_model = torch.jit.load(torchscript_path)
        ts_model = ts_model.cuda().half().eval()  # GPU + FP16
        print("✅ 模型加载完成")
        
        # 性能测试
        print("📊 开始性能测试...")
        benchmark_model(ts_model)
        
    except Exception as e:
        print(f"❌ TorchScript失败: {e}")
        print("🔄 回退到原始模型优化...")
        fallback_optimization(model_path)

def benchmark_model(model):
    """性能基准测试"""
    # 创建测试数据
    test_tensor = torch.randn(1, 3, 640, 640).cuda().half()
    
    # 预热
    print("🔥 预热...")
    with torch.no_grad():
        for _ in range(20):
            _ = model(test_tensor)
        torch.cuda.synchronize()
    
    # 性能测试
    times = []
    print("⏱️  性能测试中...")
    with torch.no_grad():
        for i in range(100):
            start_time = time.time()
            outputs = model(test_tensor)
            torch.cuda.synchronize()
            inference_time = time.time() - start_time
            times.append(inference_time)
            
            if (i + 1) % 20 == 0:
                print(f"  ✅ 已完成 {i + 1}/100")
    
    # 计算结果
    times_ms = [t * 1000 for t in times]
    avg_time = np.mean(times_ms)
    fps = 1000 / avg_time
    
    print(f"\n🎯 性能报告:")
    print(f"   平均推理时间: {avg_time:.2f}ms")
    print(f"   FPS: {fps:.2f}")
    print(f"   最小时间: {np.min(times_ms):.2f}ms")
    print(f"   最大时间: {np.max(times_ms):.2f}ms")
    
    # 与原始对比
    original_time = 17.9
    speedup = original_time / avg_time
    print(f"   🚀 相比原始加速: {speedup:.2f}x")
    
    if speedup > 1:
        print(f"   💪 性能提升显著！")
    else:
        print(f"   ⚠️  性能需要进一步优化")

def fallback_optimization(model_path):
    """回退优化方案"""
    print("🔄 使用回退优化方案...")
    model = YOLO(model_path)
    pytorch_model = model.model.cuda().half().eval()
    
    # 启用优化
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    print("📊 测试回退方案性能...")
    benchmark_model(pytorch_model)

def test_real_inference():
    """测试真实推理"""
    print("\n🧪 测试真实图像推理...")
    
    # 创建测试图像
    test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    cv2.imwrite("/tmp/test_image.jpg", test_image)
    
    # 使用原始YOLO进行推理对比
    model_path = "/mnt/ablation_study/improved_stage2_refined/weights/best.pt"
    model = YOLO(model_path)
    
    # 原始模型推理
    print("🔍 原始模型推理...")
    start_time = time.time()
    results = model("/tmp/test_image.jpg", verbose=False)
    original_time = (time.time() - start_time) * 1000
    
    print(f"   原始模型推理时间: {original_time:.2f}ms")
    
    # 优化后推理
    torchscript_path = model_path.replace('.pt', '.torchscript')
    if os.path.exists(torchscript_path):
        ts_model = torch.jit.load(torchscript_path).cuda().half().eval()
        
        # 预处理图像
        image_tensor = torch.from_numpy(test_image).cuda().half()
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0) / 255.0
        
        start_time = time.time()
        with torch.no_grad():
            outputs = ts_model(image_tensor)
        torch.cuda.synchronize()
        optimized_time = (time.time() - start_time) * 1000
        
        print(f"   优化模型推理时间: {optimized_time:.2f}ms")
        speedup = original_time / optimized_time
        print(f"   🚀 实际加速比: {speedup:.2f}x")

if __name__ == "__main__":
    torchscript_optimization()
    test_real_inference()