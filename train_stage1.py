from ultralytics import YOLO
import os


def train_stage1():
    """改进网络第一阶段：HAM10000预训练"""
    print("🚀 改进网络第一阶段：HAM10000预训练...")

    # 加载改进网络结构，使用YOLO11n预训练权重初始化
    model = YOLO("ultralytics/cfg/models/11/yolo11-vit.yaml")

    model.train(
        data="datasets/stage1_ham10000/stage1_ham10000.yaml",  # 皮肤病病灶数据集
        epochs=100,
        patience=30,
        batch=32,
        imgsz=640,
        device=[0, 1],
        workers=16,
        amp=True,
        lr0=0.01,
        # 数据增强配置（与第二阶段保持一致）
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        augment=True,
        project="ablation_study",
        name="improved_stage1",
        exist_ok=True,
        pretrained=True,  # 使用YOLO11n预训练权重
    )

    print("✅ 第一阶段预训练完成")


if __name__ == "__main__":
    train_stage1()