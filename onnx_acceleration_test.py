# onnx_acceleration_test.py
import onnxruntime as ort
import numpy as np
import time
import cv2
import os

def test_onnx_performance():
    """测试ONNX模型性能"""
    onnx_path = "/mnt/ablation_study/improved_stage2_refined/weights/best.onnx"
    
    if not os.path.exists(onnx_path):
        print("❌ ONNX模型不存在")
        return
    
    print("🚀 测试ONNX Runtime性能...")
    
    # 配置ONNX Runtime使用GPU
    providers = [
        ('CUDAExecutionProvider', {
            'device_id': 0,
            'arena_extend_strategy': 'kNextPowerOfTwo',
            'gpu_mem_limit': 8 * 1024 * 1024 * 1024,  # 8GB
        }),
        'CPUExecutionProvider'
    ]
    
    session = ort.InferenceSession(onnx_path, providers=providers)
    input_name = session.get_inputs()[0].name
    
    # 创建测试数据
    test_input = np.random.random((1, 3, 640, 640)).astype(np.float32)
    
    # 预热
    for _ in range(10):
        session.run(None, {input_name: test_input})
    
    # 性能测试
    times = []
    for i in range(100):
        start_time = time.time()
        outputs = session.run(None, {input_name: test_input})
        inference_time = time.time() - start_time
        times.append(inference_time)
        
        if (i + 1) % 20 == 0:
            print(f"  ✅ 已完成 {i + 1}/100")
    
    # 计算结果
    times_ms = [t * 1000 for t in times]
    avg_time = np.mean(times_ms)
    fps = 1000 / avg_time
    
    print(f"\n🎯 ONNX Runtime性能报告:")
    print(f"   平均推理时间: {avg_time:.2f}ms")
    print(f"   FPS: {fps:.2f}")
    print(f"   最小时间: {np.min(times_ms):.2f}ms")
    print(f"   最大时间: {np.max(times_ms):.2f}ms")
    
    # 与原始PyTorch对比
    pytorch_time = 17.9  # 你之前的PyTorch推理时间
    speedup = pytorch_time / avg_time
    print(f"   🚀 相比PyTorch加速: {speedup:.2f}x")
    
    return avg_time, fps

if __name__ == "__main__":
    test_onnx_performance()