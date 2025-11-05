#!/usr/bin/env python3
"""
改进模型第二阶段强化训练脚本 - 修复版本
目标：从第二阶段模型开始，稳定提升mAP50
"""

import os
import sys
import yaml
from pathlib import Path
import torch

def setup_offline_environment():
    """设置离线训练环境"""
    os.environ['PYTHONPATH'] = '/mnt:' + os.environ.get('PYTHONPATH', '')
    os.environ['ULTRA_OFFLINE'] = '1'
    os.environ['WANDB_MODE'] = 'offline'
    
    # 创建字体文件
    font_dir = Path('/root/.config/Ultralytics')
    font_dir.mkdir(parents=True, exist_ok=True)
    arial_font = font_dir / 'Arial.ttf'
    if not arial_font.exists():
        arial_font.touch()
        print(f"✅ 创建空字体文件: {arial_font}")
    
    # 优先使用第二阶段模型
    stage2_best = Path('/mnt/ablation_study/improved_stage2/weights/best.pt')
    if stage2_best.exists():
        print(f"✅ 使用第二阶段最佳模型: {stage2_best}")
        return str(stage2_best)
    
    # 备选：第一阶段模型
    stage1_best = Path('/mnt/ablation_study/improved_stage1/weights/best.pt')
    if stage1_best.exists():
        print(f"⚠️  使用第一阶段模型（第二阶段不存在）: {stage1_best}")
        return str(stage1_best)
    
    raise FileNotFoundError("找不到可用的模型文件")

def get_refined_config():
    """获取优化后的训练配置"""
    return {
        'model': '/mnt/ablation_study/improved_stage2/weights/best.pt',
        'data': '/mnt/datasets/stage2_pad_ufes_20/stage2_pad_ufes_20.yaml',
        'epochs': 80,           # 减少轮数，避免过拟合
        'patience': 25,         # 减少早停耐心
        'batch': 16,
        'imgsz': 640,
        'device': [0, 1],
        'workers': 8,
        'optimizer': 'AdamW',
        'lr0': 0.0001,          # 降低学习率
        'lrf': 0.00001,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        'cos_lr': True,
        'warmup_epochs': 3,
        'box': 7.0,             # 提高框损失权重
        'cls': 0.5,             # 降低分类损失权重
        'dfl': 1.5,
        'label_smoothing': 0.05, # 减少标签平滑
        'augment': True,
        'degrees': 5.0,         # 减少旋转角度
        'scale': 0.5,           # 减少尺度变换
        'mosaic': 0.3,          # 降低mosaic概率
        'mixup': 0.0,           # 禁用mixup
        'copy_paste': 0.0,      # 禁用copy-paste
        'close_mosaic': 10,
        'project': '/mnt/ablation_study',
        'name': 'improved_stage2_refined',
        'exist_ok': False,
        'verbose': True,
        'amp': True,
        'save': True,
        'save_period': 10
    }

def refined_training():
    """执行优化后的训练"""
    from ultralytics import YOLO
    
    print("\n🎯 开始优化训练...")
    
    # 获取模型路径
    model_path = setup_offline_environment()
    
    # 加载优化配置
    config = get_refined_config()
    config['model'] = model_path  # 使用检测到的模型路径
    
    print(f"📈 训练起点: {Path(model_path).parent.parent.name} 模型")
    print(f"🎯 目标: 从0.738提升到0.78+")
    
    # 加载模型
    try:
        model = YOLO(config['model'])
        print(f"✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        print("💡 尝试使用YOLO默认模型...")
        # 如果自定义模型加载失败，使用基础YOLO模型
        model = YOLO('yolo11n.pt')
        config['model'] = 'yolo11n.pt'
    
    # 训练配置
    train_args = {
        'data': config['data'],
        'epochs': config['epochs'],
        'patience': config['patience'],
        'batch': config['batch'],
        'imgsz': config['imgsz'],
        'device': config['device'],
        'workers': config['workers'],
        'optimizer': config['optimizer'],
        'lr0': config['lr0'],
        'lrf': config['lrf'],
        'momentum': config['momentum'],
        'weight_decay': config['weight_decay'],
        'cos_lr': config['cos_lr'],
        'warmup_epochs': config['warmup_epochs'],
        'box': config['box'],
        'cls': config['cls'],
        'dfl': config['dfl'],
        'label_smoothing': config['label_smoothing'],
        'augment': config['augment'],
        'degrees': config['degrees'],
        'scale': config['scale'],
        'mosaic': config['mosaic'],
        'mixup': config['mixup'],
        'copy_paste': config['copy_paste'],
        'close_mosaic': config['close_mosaic'],
        'project': config['project'],
        'name': config['name'],
        'exist_ok': config['exist_ok'],
        'verbose': config['verbose'],
        'amp': config['amp'],
        'save': config['save'],
        'save_period': config.get('save_period', -1),
    }
    
    print("\n📋 优化训练配置:")
    print(f"   模型: {Path(config['model']).name}")
    print(f"   学习率: {config['lr0']} → {config['lrf']}")
    print(f"   损失权重: box={config['box']}, cls={config['cls']}")
    print(f"   数据增强: 旋转{config['degrees']}°, 尺度{config['scale']}")
    print(f"   训练轮数: {config['epochs']}")
    
    # 执行训练
    print("\n🚀 启动优化训练...")
    results = model.train(**train_args)
    
    return results

def main():
    """主函数"""
    print("=" * 60)
    print("🎯 改进模型优化训练 - 修复版本")
    print("=" * 60)
    print("策略: 从第二阶段模型开始，使用温和参数稳定提升")
    
    try:
        # 执行优化训练
        results = refined_training()
        
        print("\n" + "=" * 60)
        print("📊 训练完成")
        print("=" * 60)
        print("下一步建议:")
        print("1. 检查训练日志中的mAP50曲线")
        print("2. 如果性能提升，考虑使用TensorRT加速")
        print("3. 如果性能下降，调整学习率或数据增强参数")
        
    except Exception as e:
        print(f"❌ 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == '__main__':
    sys.exit(main())