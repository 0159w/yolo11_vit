# use_ultralytics_export.py
from ultralytics import YOLO
import os

def ultralytics_tensorrt_export():
    """使用Ultralytics内置的TensorRT导出"""
    model_path = "/mnt/ablation_study/improved_stage2_refined/weights/best.pt"
    
    print("🚀 使用Ultralytics内置TensorRT导出...")
    model = YOLO(model_path)
    
    try:
        # 使用Ultralytics的export功能，它会自动处理TensorRT转换
        model.export(
            format='engine',  # 直接导出TensorRT引擎
            imgsz=640,
            half=True,       # FP16精度
            device=0,        # 使用GPU 0
            workspace=4,     # 4GB工作空间
            verbose=False    # 减少输出
        )
        
        engine_path = model_path.replace('.pt', '.engine')
        if os.path.exists(engine_path):
            size_mb = os.path.getsize(engine_path) / (1024**2)
            print(f"✅ TensorRT引擎导出成功！")
            print(f"📁 文件: {engine_path}")
            print(f"📊 大小: {size_mb:.2f} MB")
            return engine_path
            
    except Exception as e:
        print(f"❌ TensorRT导出失败: {e}")
        print("🔄 回退到ONNX + ONNX Runtime方案")
        return None

if __name__ == "__main__":
    result = ultralytics_tensorrt_export()
    if result:
        print("\n🎉 TensorRT转换成功！")
    else:
        print("\n💡 将使用ONNX Runtime进行加速")