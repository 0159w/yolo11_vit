

# YOLO_VIT

基于 Ultralytics YOLO 的皮肤病变检测项目，包含模型训练、推理和 TensorRT 部署支持。

## 项目简介

本项目是一个基于 YOLOv8/YOLO11 的皮肤病变检测系统，支持多阶段训练、模型导出和 TensorRT 加速推理。项目使用了 HAM10000 和 PAD-UFES 皮肤病变数据集进行模型训练和验证。

## 功能特性

- **多阶段训练**: 支持 Stage 1 和 Stage 2 的渐进式训练策略
- **模型导出**: 支持导出为 ONNX、TorchScript、TensorRT 等多种格式
- **推理预测**: 提供 Python inference 接口，支持图像和视频推理
- **TensorRT 加速**: 可将模型转换为 TensorRT Engine 以获得更高推理速度
- **MobileViT 集成**: 支持 Vision Transformer 骨干网络

## 快速开始

### 环境配置

```bash
pip install -r requirements.txt
```

或在项目根目录运行:
```bash
python install_dependencies.py
```

### 训练模型

基础训练:
```bash
python train_baseline.py
```

分阶段训练:
```bash
python train_stage1.py  # 第一阶段
python train_stage2.py  # 第二阶段
```

增强训练:
```bash
python train_stage2_enhanced.py
```

### 模型推理

```bash
python infer.py --model yolo11n.pt --source path/to/image.jpg
```

TensorRT 推理:
```bash
python infer_trt.py --engine yolo11n.engine --source path/to/image.jpg
```

### 模型导出

导出为 ONNX:
```bash
python export_onnx.py
```

导出为 TensorRT:
```bash
python convert_to_tensorrt.py --model yolo11n.pt --precision fp16
```

## 项目结构

```
├── infer.py                    # 推理脚本
├── infer_trt.py                # TensorRT 推理脚本
├── train_baseline.py           # 基础训练
├── train_stage1.py             # 第一阶段训练
├── train_stage2.py             # 第二阶段训练
├── train_stage2_enhanced.py     # 增强训练
├── convert_to_tensorrt.py       # TensorRT 转换
├── export_onnx.py             # ONNX 导出
├── ultralytics/                # YOLO 框架核心代码
│   ├── cfg/                   # 配置文件
│   ├── models/                # 模型定义
│   ├── nn/                   # 神经网络模块
│   └── utils/                 # 工具函数
├── mobilemodel/               # MobileViT 模型
└── enhanced_config.yaml      # 增强配置
```

## 使用示例

### Python API

```python
from ultralytics import YOLO

# 加载模型
model = YOLO('yolo11n.pt')

# 推理预测
results = model.predict('image.jpg', conf=0.25, iou=0.45)

# 可视化结果
results[0].save('output.jpg')
```

### 命令行使用

```bash
# 训练
yolo detect train data=coco128.yaml model=yolo11n.pt epochs=100

# 验证
yolo detect val model=yolo11n.pt data=coco128.yaml

# 预测
yolo predict model=yolo11n.pt source=image.jpg
```

## 模型配置

配置文件位于 `ultralytics/cfg/models/` 目录下，支持多种模型架构：
- YOLOv8 (yolov8n.yaml - yolov8x.yaml)
- YOLOv9 (yolov9c.yaml, yolov9e.yaml)
- YOLOv10 (yolov10n.yaml - yolov10x.yaml)
- YOLO11 (yolo11n.yaml - yolo11x.yaml)
- 以及分类、分割、姿态估计等任务配置

## 依赖要求

- Python >= 3.8
- PyTorch >= 1.7
- OpenCV
- NumPy
- Pillow
- PyYAML
- TensorRT (用于 TensorRT 推理)

## 许可证

本项目基于 Ultralytics YOLO 框架，遵循 AGPL-3.0 许可证。