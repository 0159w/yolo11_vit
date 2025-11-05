# simple_torchscript_convert.py
from ultralytics import YOLO

def simple_torchscript_convert():
    """最简单的TorchScript转换"""
    model_path = "/mnt/ablation_study/improved_stage2_refined/weights/best.pt"
    
    print("🚀 开始TorchScript转换...")
    
    # 加载模型
    model = YOLO(model_path)
    
    # 导出TorchScript - 最稳定的格式
    model.export(format='torchscript')
    
    torchscript_path = model_path.replace('.pt', '.torchscript')
    print(f"✅ TorchScript转换完成！")
    print(f"📁 生成的文件: {torchscript_path}")

if __name__ == "__main__":
    simple_torchscript_convert()