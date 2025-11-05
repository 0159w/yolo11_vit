from ultralytics import YOLO


def train_baseline():
    """原始YOLO11n网络 - 单阶段训练（作为基线）"""
    print("🔬 训练原始YOLO11n基线模型（单阶段）...")

    model = YOLO("yolo11n.pt")  # 原始网络结构

    model.train(
        data="datasets/stage2_pad_ufes_20/stage2_pad_ufes_20.yaml",  # 直接目标数据集
        epochs=100,
        patience=20,
        batch=32,
        imgsz=640,
        device=[0, 1],
        workers=16,
        amp=True,
        lr0=0.01,
        # 统一的数据增强配置
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        augment=True,
        project="ablation_study",
        name="baseline_single_stage",
        exist_ok=True,
    )

    print("✅ 基线模型训练完成")


if __name__ == "__main__":
    train_baseline()