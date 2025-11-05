from ultralytics import YOLO
import os


def train_stage2():
    """改进网络第二阶段：PAD-UFES-20微调"""
    print("🔬 改进网络第二阶段：PAD-UFES-20微调...")

    # 加载第一阶段训练好的权重
    stage1_weights = "ablation_study/improved_stage1/weights/best.pt"

    if not os.path.exists(stage1_weights):
        print("❌ 未找到第一阶段权重，请先运行 train_stage1.py")
        return

    model = YOLO(stage1_weights)

    model.train(
        data="datasets/stage2_pad_ufes_20/stage2_pad_ufes_20.yaml",  # 目标数据集
        epochs=50,  # 微调阶段epochs较少
        patience=15,
        batch=32,
        imgsz=640,
        device=[0, 1],
        workers=16,
        amp=True,
        lr0=0.001,  # 微调阶段学习率较低
        # 必须与基线模型相同的数据增强！！！
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        augment=True,
        project="ablation_study",
        name="improved_stage2",
        exist_ok=True,
    )

    print("✅ 第二阶段微调完成")


if __name__ == "__main__":
    train_stage2()