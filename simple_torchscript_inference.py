# simple_torchscript_inference.py
from ultralytics import YOLO
import time

def simple_torchscript_inference():
    """使用TorchScript模型推理"""
    torchscript_path = "/mnt/ablation_study/improved_stage2_refined/weights/best.torchscript"
    
    print("🚀 加载TorchScript模型...")
    
    # 加载TorchScript模型
    model = YOLO(torchscript_path)
    
    # 性能测试
    print("⏱️  性能测试...")
    start_time = time.time()
    
    # 推理
    results = model("https://ultralytics.com/images/bus.jpg")
    
    inference_time = (time.time() - start_time) * 1000
    print(f"✅ 推理完成！时间: {inference_time:.2f}ms")
    
    # 显示结果
    results[0].show()

if __name__ == "__main__":
    simple_torchscript_inference()