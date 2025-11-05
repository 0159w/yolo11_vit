#!/usr/bin/env python3
"""
性能分析脚本 - 对比所有模型性能
"""

import yaml
from pathlib import Path
from ultralytics import YOLO

def analyze_all_models():
    """分析所有模型的性能"""
    models = {
        'baseline': '/mnt/ablation_study/baseline_single_stage/weights/best.pt',
        'stage1': '/mnt/ablation_study/improved_stage1/weights/best.pt', 
        'stage2': '/mnt/ablation_study/improved_stage2/weights/best.pt',
        'enhanced': '/mnt/ablation_study/improved_stage2_enhanced/weights/best.pt'
    }
    
    results = {}
    
    for name, model_path in models.items():
        if Path(model_path).exists():
            print(f"🔍 分析 {name} 模型...")
            model = YOLO(model_path)
            metrics = model.val(
                data='/mnt/datasets/stage2_pad_ufes_20/stage2_pad_ufes_20.yaml',
                split='val',
                verbose=False
            )
            results[name] = {
                'mAP50': metrics.box.map50,
                'mAP': metrics.box.map,
                'parameters': sum(p.numel() for p in model.model.parameters())
            }
    
    # 打印对比结果
    print("\n" + "=" * 60)
    print("📊 所有模型性能对比")
    print("=" * 60)
    for name, result in results.items():
        print(f"{name:>10}: mAP50={result['mAP50']:.4f}, mAP={result['mAP']:.4f}, Params={result['parameters']:,}")

if __name__ == '__main__':
    analyze_all_models()