# export_onnx.py
from ultralytics import YOLO

MODEL_PATH = "/mnt/ablation_study/improved_stage2_refined/weights/best.pt"
ONNX_PATH = "/mnt/best.onnx"

print("🚀 开始导出 ONNX 模型...")
model = YOLO(MODEL_PATH)
model.export(
    format='onnx',
    imgsz=640,
    dynamic=False,
    simplify=True,  # 自动优化
    opset=12,
    device='cuda'
)
print(f"✅ ONNX 模型已保存: {ONNX_PATH}")