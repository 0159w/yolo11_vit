# simple_tensorrt_convert.py
from ultralytics import YOLO

def simple_tensorrt_convert():
    """最简单的TensorRT转换"""
    model_path = "/mnt/ablation_study/improved_stage2_refined/weights/best.pt"
    
    print("🚀 开始TensorRT转换...")
    
    # 加载模型
    model = YOLO(model_path)
    
    # 直接导出TensorRT - 最简单的参数
    model.export(format='engine')
    
    print("✅ TensorRT转换完成！")
    print(f"📁 生成的引擎文件: {model_path.replace('.pt', '.engine')}")

if __name__ == "__main__":
    simple_tensorrt_convert()