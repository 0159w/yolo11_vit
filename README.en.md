# YOLO_VIT

A skin lesion detection project based on Ultralytics YOLO, supporting model training, inference, and TensorRT deployment.

## Project Overview

This project is a skin lesion detection system based on YOLOv8/YOLO11, supporting multi-stage training, model export, and TensorRT-accelerated inference. The model is trained and validated using the HAM10000 and PAD-UFES skin lesion datasets.

## Features

- **Multi-stage Training**: Supports progressive training strategies for Stage 1 and Stage 2
- **Model Export**: Supports export to multiple formats including ONNX, TorchScript, and TensorRT
- **Inference**: Provides Python inference interface for image and video inference
- **TensorRT Acceleration**: Convert models to TensorRT Engine for higher inference speed
- **MobileViT Integration**: Supports Vision Transformer backbones

## Quick Start

### Environment Setup

```bash
pip install -r requirements.txt
```

Or run in the project root directory:
```bash
python install_dependencies.py
```

### Train the Model

Basic training:
```bash
python train_baseline.py
```

Multi-stage training:
```bash
python train_stage1.py  # Stage 1
python train_stage2.py  # Stage 2
```

Enhanced training:
```bash
python train_stage2_enhanced.py
```

### Model Inference

```bash
python infer.py --model yolo11n.pt --source path/to/image.jpg
```

TensorRT Inference:
```bash
python infer_trt.py --engine yolo11n.engine --source path/to/image.jpg
```

### Model Export

Export to ONNX:
```bash
python export_onnx.py
```

Export to TensorRT:
```bash
python convert_to_tensorrt.py --model yolo11n.pt --precision fp16
```

## Project Structure

```
├── infer.py                    # Inference script
├── infer_trt.py                # TensorRT inference script
├── train_baseline.py           # Baseline training
├── train_stage1.py             # Stage 1 training
├── train_stage2.py             # Stage 2 training
├── train_stage2_enhanced.py    # Enhanced training
├── convert_to_tensorrt.py      # TensorRT conversion
├── export_onnx.py              # ONNX export
├── ultralytics/                # YOLO framework core code
│   ├── cfg/                   # Configuration files
│   ├── models/                # Model definitions
│   ├── nn/                    # Neural network modules
│   └── utils/                 # Utility functions
├── mobilemodel/               # MobileViT model
└── enhanced_config.yaml       # Enhanced configuration
```

## Usage Examples

### Python API

```python
from ultralytics import YOLO

# Load model
model = YOLO('yolo11n.pt')

# Perform inference
results = model.predict('image.jpg', conf=0.25, iou=0.45)

# Save visualization
results[0].save('output.jpg')
```

### Command Line Usage

```bash
# Train
yolo detect train data=coco128.yaml model=yolo11n.pt epochs=100

# Validate
yolo detect val model=yolo11n.pt data=coco128.yaml

# Predict
yolo predict model=yolo11n.pt source=image.jpg
```

## Model Configuration

Configuration files are located in the `ultralytics/cfg/models/` directory and support multiple architectures:
- YOLOv8 (yolov8n.yaml - yolov8x.yaml)
- YOLOv9 (yolov9c.yaml, yolov9e.yaml)
- YOLOv10 (yolov10n.yaml - yolov10x.yaml)
- YOLO11 (yolo11n.yaml - yolo11x.yaml)
- Plus configurations for classification, segmentation, and pose estimation tasks

## Dependencies

- Python >= 3.8
- PyTorch >= 1.7
- OpenCV
- NumPy
- Pillow
- PyYAML
- TensorRT (for TensorRT inference)

## License

This project is based on the Ultralytics YOLO framework and is licensed under the AGPL-3.0 license.