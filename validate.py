# validate.py
from ultralytics import YOLO

def main():
    model_path = '/mnt/ablation_study/improved_stage2_refined/weights/best.pt'
    data_yaml = '/mnt/datasets/stage2_pad_ufes_20/stage2_pad_ufes_20.yaml'

    print("🚀 加载模型...")
    model = YOLO(model_path)

    print("🔍 开始验证...")
    results = model.val(
        data=data_yaml,
        imgsz=640,
        batch=16,
        device='0,1',
        save=True,
        project='/mnt/ablation_study',
        name='improved_stage2_refined_val',
        exist_ok=True,
        verbose=True
    )

    print("\n✅ 验证完成！")
    print(f"mAP50:  {results.box.map:.4f}")
    print(f"mAP50-95: {results.box.map50_95:.4f}")
    print(f"Precision: {results.box.precision:.4f}")
    print(f"Recall: {results.box.recall:.4f}")

if __name__ == "__main__":
    main()