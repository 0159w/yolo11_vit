# YOLOv11 + MobileViT 皮肤病变检测

## 介绍
基于MobileViT多模块融合的YOLO皮肤病变检测系统，聚焦于皮肤病变区域的精准定位任务，提出一种基于YOLO架构的改进型检测框架。以YOLOv11n为基础，引入MobileViT-small作为骨干网络，融合CBAM注意力机制、ASPP多尺度空洞卷积、SelectIndex特征选择模块以及Dropout正则化层，构建具备强特征建模能力与抗过拟合特性的轻量化检测模型。经TensorRT加速后推理仅需2.73ms/帧（RTX 4090上约366 FPS），mAP50达到0.766，较基线提升4.8%。

## 软件架构
- **深度学习框架**：PyTorch 2.7.0 + Ultralytics 8.3.173
- **主干网络**：MobileViT-Small（HuggingFace 预训练权重）
- **自定义模块**：CBAM 注意力、ASPP 多尺度空洞卷积、SPPF 快速空间金字塔池化、SelectIndex 特征选择
- **模型配置**：YAML 驱动，位于 `ultralytics/cfg/models/11/yolo11-vit.yaml`
- **推理加速**：ONNX 导出 + TensorRT FP16 引擎
- **数据集**：HAM10000（预训练）+ PAD_UFES_20（微调），划分比例 8:2

## 项目结构
yolo_vit/
├── datasets/ # 数据集配置（yaml文件）
├── ultralytics/
│ ├── nn/modules/
│ │ ├── mobilevit.py # MobileViTBackbone主干网络
│ │ ├── conv.py # CBAM、ASPP模块实现
│ │ └── block.py # SPPF模块
│ └── cfg/models/11/
│ └── yolo11-vit.yaml # 模型配置文件
├── train_stage1.py # 第一阶段预训练脚本
├── train_stage2.py # 第二阶段微调脚本
├── export_onnx.py # ONNX导出脚本
├── infer_trt.py # TensorRT推理脚本
├── infer.py # PyTorch推理脚本
└── weights/ # 训练权重存放目录

## 安装教程

### 1.  克隆仓库到本地
    ```bash
    git clone https://gitee.com/wangjiaqing0801/yolo_vit.git
    cd yolo_vit

2.安装依赖
    pip install torch==2.7.0 torchvision==0.22.0
    pip install ultralytics==8.3.173 opencv-python==4.10.0.84
    pip install numpy==1.26.4 Pillow==11.1.0

3.下载预训练权重（可选，训练时会自动下载）

    MobileViT-Small 预训练权重会自动从 HuggingFace 本地缓存加载

    或手动放置于 mobilemodel/ 目录下

4.准备数据集

    下载 HAM10000 和 PAD_UFES_20 数据集

    按 YAML 配置文件中的路径放置图片和标注

#### 使用说明

1.第一阶段预训练（HAM10000数据集，100 epochs）
    python train_stage1.py

2.第二阶段微调（PAD_UFES_20数据集，50 epochs）
    python train_stage2.py

3.PyTorch 模型推理
    python infer.py --image test.jpg --weights weights/best.pt

4.导出 ONNX 模型
    python export_onnx.py

5.TensorRT 加速推理
    # 先将 ONNX 转为 TensorRT engine
    trtexec --onnx=best.onnx --saveEngine=best.engine --fp16
    # 使用 engine 推理
    python infer_trt.py --engine best.engine --image test.jpg

#### 模型性能
指标	YOLOv11n（基线）	改进模型	提升
mAP50	0.731	0.766	+4.8%
参数量	2.58M	7.94M	—
推理速度（PyTorch）	25.6 ms/帧	17.9 ms/帧	+30%
推理速度（TensorRT）	—	2.73 ms/帧	约6.5倍
训练硬件：NVIDIA RTX 4090（24GB显存），矩池云平台

#### 参与贡献

本项目为个人学习作品，由本人独立完成。参与贡献：

1.Fork 本仓库

2.提交代码

#### 关联项目
本模型已集成至 医智通 AI 问诊系统（Django Web 平台），支持用户上传皮肤图片并实时返回检测结果。

项目地址：https://gitee.com/wangjiaqing0801/Intelligent_Healthcare

#### 许可证
本项目为个人学习作品，仅供学习与研究使用。
