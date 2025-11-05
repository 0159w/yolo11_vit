# infer.py
from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import json

def load_model(model_path):
    print(f"🚀 加载模型: {model_path}")
    return YOLO(model_path)

def run_inference(model, image_path, conf_threshold=0.25, iou_threshold=0.45):
    print(f"🔍 推理图像: {image_path}")
    results = model.predict(
        source=image_path,
        imgsz=640,
        conf=conf_threshold,
        iou=iou_threshold,
        device='0',
        verbose=False,
        max_det=300,
        agnostic_nms=False,
        classes=None,
        line_width=2,
        show_labels=True,
        show_conf=True,
        save=False
    )
    return results[0]

def visualize_results(image_path, results, save_dir='output'):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")

    names = results.names
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(9, 3), dtype=int).tolist()

    for box in results.boxes:
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        conf = box.conf.cpu().numpy()[0]
        cls_id = int(box.cls.cpu().numpy()[0])
        label = f"{names[cls_id]} {conf:.2f}"
        color = colors[cls_id]

        cv2.rectangle(img, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), color, 2)
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (xyxy[0], xyxy[1]-20), (xyxy[0]+w, xyxy[1]), color, -1)
        cv2.putText(img, label, (xyxy[0], xyxy[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    save_path = Path(save_dir) / "infer_result.png"
    save_path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(save_path), img)
    print(f"✅ 检测结果图已保存: {save_path}")
    return img

def export_results(results, output_json='output/results.json'):
    detections = []
    names = results.names
    for box in results.boxes:
        det = {
            "class_id": int(box.cls.cpu().numpy()[0]),
            "class_name": names[int(box.cls.cpu().numpy()[0])],
            "confidence": float(box.conf.cpu().numpy()[0]),
            "bbox": box.xyxy[0].cpu().numpy().astype(int).tolist()
        }
        detections.append(det)

    Path(output_json).parent.mkdir(exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(detections, f, indent=2, ensure_ascii=False)
    print(f"✅ 检测结果已导出: {output_json}")
    return detections

def main():
    MODEL_PATH = "/mnt/ablation_study/improved_stage2_refined/weights/best.pt"
    IMAGE_PATH = "/mnt/test.png"
    CONF_THRESHOLD = 0.25
    IOU_THRESHOLD = 0.45

    model = load_model(MODEL_PATH)
    results = run_inference(model, IMAGE_PATH, CONF_THRESHOLD, IOU_THRESHOLD)
    visualize_results(IMAGE_PATH, results)
    detections = export_results(results)

    print("\n📋 检测结果:")
    for det in detections:
        print(f"  {det['class_name']} ({det['confidence']:.2f}): {det['bbox']}")
    print(f"\n🎉 推理完成！共检测到 {len(detections)} 个病变。")

if __name__ == "__main__":
    main()