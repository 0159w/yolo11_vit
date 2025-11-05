#!/usr/bin/env python3
"""
依赖安装脚本 - 解决缺失模块问题
"""

import subprocess
import sys
import os

def run_command(cmd):
    """运行命令并检查结果"""
    print(f"🔧 执行: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ 命令执行失败: {cmd}")
        print(f"错误输出: {result.stderr}")
        return False
    else:
        print(f"✅ 成功: {cmd}")
        return True

def check_module(module_name):
    """检查模块是否已安装"""
    try:
        __import__(module_name)
        print(f"✅ {module_name} 已安装")
        return True
    except ImportError:
        print(f"❌ {module_name} 未安装")
        return False

def install_dependencies():
    """安装所有必需的依赖"""
    
    print("=" * 60)
    print("📦 开始安装强化训练依赖")
    print("=" * 60)
    
    # 检查当前环境
    print("\n🔍 检查当前Python环境...")
    print(f"Python路径: {sys.executable}")
    print(f"Python版本: {sys.version}")
    
    # 必需的核心依赖
    core_dependencies = [
        "ultralytics==8.3.27",
        "opencv-python==4.9.0.80",
        "numpy==1.26.4",
        "torch==2.8.0+cu128",
        "torchvision==0.18.0+cu128",
        "Pillow==10.2.0",
        "PyYAML==6.0.1",
        "matplotlib==3.8.3",
        "seaborn==0.13.2",
        "tqdm==4.66.2",
        "scikit-learn==1.4.1.post1",
        "scipy==1.12.0",
        "psutil==5.9.8"
    ]
    
    # 可选依赖（用于高级功能）
    optional_dependencies = [
        "albumentations==1.3.1",
        "imgaug==0.4.0",
        "plotly==5.19.0",
        "rich==13.7.1",
        "wandb==0.16.6",
        "thop==0.1.1-2209072238",
        "fvcore==0.1.5.post20221221"
    ]
    
    print("\n📦 安装核心依赖...")
    success_count = 0
    for dep in core_dependencies:
        if run_command(f"pip install {dep}"):
            success_count += 1
    
    print(f"\n📊 核心依赖安装结果: {success_count}/{len(core_dependencies)}")
    
    print("\n📦 安装可选依赖...")
    optional_success = 0
    for dep in optional_dependencies:
        if run_command(f"pip install {dep}"):
            optional_success += 1
    
    print(f"\n📊 可选依赖安装结果: {optional_success}/{len(optional_dependencies)}")
    
    # 验证安装
    print("\n🔍 验证关键模块安装...")
    key_modules = [
        "ultralytics",
        "cv2", 
        "torch",
        "torchvision",
        "numpy",
        "PIL",
        "yaml",
        "matplotlib"
    ]
    
    verification_results = []
    for module in key_modules:
        verification_results.append(check_module(module))
    
    success_rate = sum(verification_results) / len(verification_results)
    
    print("\n" + "=" * 60)
    print("📊 安装总结")
    print("=" * 60)
    print(f"核心依赖: {success_count}/{len(core_dependencies)}")
    print(f"可选依赖: {optional_success}/{len(optional_dependencies)}")
    print(f"模块验证: {sum(verification_results)}/{len(verification_results)}")
    
    if success_rate >= 0.8:
        print("🎉 依赖安装基本完成，可以开始训练!")
        return True
    else:
        print("⚠️  部分依赖安装失败，可能需要手动安装")
        return False

if __name__ == "__main__":
    success = install_dependencies()
    sys.exit(0 if success else 1)