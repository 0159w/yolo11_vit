import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split
import json
import yaml


def create_migration_datasets():
    """为迁移学习创建两个独立的数据集"""

    print("开始创建迁移学习数据集...")

    # 创建目录结构
    create_directories()

    # 处理阶段一：HAM10000数据集
    print("\n" + "=" * 50)
    print("阶段一：处理HAM10000数据集（预训练基础）")
    print("=" * 50)
    ham_results = process_ham10000_stage1()

    # 处理阶段二：PAD-UFES-20数据集
    print("\n" + "=" * 50)
    print("阶段二：处理PAD-UFES-20数据集（域适应微调）")
    print("=" * 50)
    pad_results = process_pad_ufes_20_stage2()

    # 生成统计报告
    generate_migration_statistics(ham_results, pad_results)

    # 创建YAML配置文件
    create_migration_yaml_configs()

    print("\n迁移学习数据集创建完成！")


def create_directories():
    """创建迁移学习目录结构"""

    # 阶段一：HAM10000专用目录
    stage1_dirs = [
        'datasets/stage1_ham10000/images/train',
        'datasets/stage1_ham10000/images/val',
        'datasets/stage1_ham10000/labels/train',
        'datasets/stage1_ham10000/labels/val'
    ]

    # 阶段二：PAD-UFES-20专用目录
    stage2_dirs = [
        'datasets/stage2_pad_ufes_20/images/train',
        'datasets/stage2_pad_ufes_20/images/val',
        'datasets/stage2_pad_ufes_20/labels/train',
        'datasets/stage2_pad_ufes_20/labels/val'
    ]

    for directory in stage1_dirs + stage2_dirs:
        os.makedirs(directory, exist_ok=True)

    print("目录结构创建完成")


def process_ham10000_stage1():
    """处理HAM10000数据集 - 阶段一"""

    # 读取元数据
    metadata_path = 'datasets/HAM10000/HAM10000_metadata.csv'
    df = pd.read_csv(metadata_path)
    print(f"HAM10000原始数据: {len(df)} 条记录")

    # 阶段一诊断映射（8个类别，不含SCC）
    diagnosis_map = {
        'akiec': 1,  # 光化性角化病
        'bcc': 2,  # 基底细胞癌
        'bkl': 3,  # 良性角化病
        'df': 4,  # 皮肤纤维瘤
        'mel': 5,  # 黑色素瘤
        'nv': 6,  # 色素痣
        'vasc': 7  # 血管病变
    }

    print("HAM10000类别分布:")
    print(df['dx'].value_counts())

    def find_ham_image_path(image_id):
        """查找HAM10000图片路径"""
        for part in ['part_1', 'part_2']:
            for ext in ['.jpg', '.png']:
                path = f'datasets/HAM10000/HAM10000_images_{part}/{image_id}{ext}'
                if os.path.exists(path):
                    return path
        return None

    # 收集有效样本
    valid_samples = []
    missing_count = 0

    for _, row in df.iterrows():
        image_path = find_ham_image_path(row['image_id'])
        if image_path and row['dx'] in diagnosis_map:
            valid_samples.append({
                'image_id': row['image_id'],
                'image_path': image_path,
                'diagnosis': row['dx'],
                'class_id': diagnosis_map[row['dx']],
                'source': 'ham10000'
            })
        else:
            missing_count += 1

    print(f"HAM10000有效图片: {len(valid_samples)} 张, 缺失: {missing_count} 张")

    # 分层划分训练集和验证集
    train_samples, val_samples = train_test_split(
        valid_samples,
        test_size=0.2,
        random_state=42,
        stratify=[s['diagnosis'] for s in valid_samples]
    )

    # 处理训练集和验证集
    process_stage_samples(train_samples, 'stage1_ham10000', 'train')
    process_stage_samples(val_samples, 'stage1_ham10000', 'val')

    print(f"HAM10000处理完成: {len(train_samples)}训练 + {len(val_samples)}验证")

    return {
        'total': len(valid_samples),
        'train': len(train_samples),
        'val': len(val_samples),
        'missing': missing_count,
        'classes': 8  # 阶段一8个类别
    }


def process_pad_ufes_20_stage2():
    """处理PAD-UFES-20数据集 - 阶段二"""

    # 读取元数据
    metadata_path = 'datasets/PAD_UFES_20/metadata.csv'
    df = pd.read_csv(metadata_path)
    print(f"PAD-UFES-20原始数据: {len(df)} 条记录")

    # 阶段二诊断映射（9个类别，包含SCC）
    diagnosis_map = {
        'BCC': 2,  # 基底细胞癌
        'ACK': 1,  # 光化性角化病 (akiec)
        'NEV': 6,  # 色素痣 (nv)
        'SEK': 3,  # 良性角化病 (bkl)
        'SCC': 8,  # 鳞状细胞癌 (新增类别)
        'MEL': 5,  # 黑色素瘤
    }

    print("PAD-UFES-20类别分布:")
    print(df['diagnostic'].value_counts())

    def find_pad_image_path(img_id):
        """查找PAD-UFES-20图片路径"""
        for part in ['part_1', 'part_2', 'part_3']:
            for ext in ['.jpg', '.png', '.jpeg']:
                path = f'datasets/PAD_UFES_20/imgs_{part}/{img_id}{ext}'
                if os.path.exists(path):
                    return path
                # 尝试无扩展名
                path_alt = f'datasets/PAD_UFES_20/imgs_{part}/{img_id}'
                if os.path.exists(path_alt):
                    return path_alt
        return None

    # 收集有效样本
    valid_samples = []
    missing_count = 0

    for _, row in df.iterrows():
        img_id = row['img_id']
        diagnosis = row['diagnostic']

        image_path = find_pad_image_path(img_id)
        if image_path and diagnosis in diagnosis_map:
            valid_samples.append({
                'image_id': img_id,
                'image_path': image_path,
                'diagnosis': diagnosis,
                'class_id': diagnosis_map[diagnosis],
                'source': 'pad_ufes_20'
            })
        else:
            if not image_path:
                missing_count += 1

    print(f"PAD-UFES-20有效图片: {len(valid_samples)} 张, 缺失: {missing_count} 张")

    # 划分训练集和验证集
    train_samples, val_samples = train_test_split(
        valid_samples,
        test_size=0.2,
        random_state=42,
        stratify=[s['diagnosis'] for s in valid_samples]
    )

    # 处理训练集和验证集
    process_stage_samples(train_samples, 'stage2_pad_ufes_20', 'train')
    process_stage_samples(val_samples, 'stage2_pad_ufes_20', 'val')

    print(f"PAD-UFES-20处理完成: {len(train_samples)}训练 + {len(val_samples)}验证")

    return {
        'total': len(valid_samples),
        'train': len(train_samples),
        'val': len(val_samples),
        'missing': missing_count,
        'classes': 9  # 阶段二9个类别
    }


def process_stage_samples(samples, stage_name, subset):
    """处理指定阶段的数据样本"""
    processed_count = 0

    for sample in samples:
        try:
            # 复制图片
            src_path = sample['image_path']
            _, ext = os.path.splitext(src_path)
            if not ext:
                ext = '.jpg'

            dst_image_path = f'datasets/{stage_name}/images/{subset}/{sample["image_id"]}{ext}'
            shutil.copy2(src_path, dst_image_path)

            # 创建YOLO标签文件
            label_path = f'datasets/{stage_name}/labels/{subset}/{sample["image_id"]}.txt'
            with open(label_path, 'w') as f:
                # 伪边界框：覆盖85%图像区域
                f.write(f'{sample["class_id"]} 0.5 0.5 0.85 0.85\n')

            processed_count += 1

        except Exception as e:
            print(f"处理图片 {sample['image_id']} 时出错: {e}")

    print(f"  {subset}集: 成功处理 {processed_count}/{len(samples)} 个样本")


def generate_migration_statistics(ham_results, pad_results):
    """生成迁移学习统计报告"""

    stats = {
        'migration_strategy': {
            'stage1': 'HAM10000预训练（基础特征学习）',
            'stage2': 'PAD-UFES-20微调（域适应）'
        },
        'stage1_ham10000': {
            'total_images': ham_results['total'],
            'train_images': ham_results['train'],
            'val_images': ham_results['val'],
            'classes': ham_results['classes'],
            'class_names': ['normal_skin', 'akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
        },
        'stage2_pad_ufes_20': {
            'total_images': pad_results['total'],
            'train_images': pad_results['train'],
            'val_images': pad_results['val'],
            'classes': pad_results['classes'],
            'class_names': ['normal_skin', 'akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc', 'scc']
        }
    }

    # 保存统计信息
    with open('datasets/migration_statistics.json', 'w') as f:
        json.dump(stats, f, indent=2)

    print("\n" + "=" * 50)
    print("迁移学习数据集统计")
    print("=" * 50)
    print(f"阶段一 (HAM10000): {ham_results['total']} 张图片, {ham_results['classes']} 个类别")
    print(f"  - 训练集: {ham_results['train']} 张")
    print(f"  - 验证集: {ham_results['val']} 张")
    print(f"阶段二 (PAD-UFES-20): {pad_results['total']} 张图片, {pad_results['classes']} 个类别")
    print(f"  - 训练集: {pad_results['train']} 张")
    print(f"  - 验证集: {pad_results['val']} 张")
    print(f"总计: {ham_results['total'] + pad_results['total']} 张图片")


def create_migration_yaml_configs():
    """创建迁移学习YAML配置文件"""

    # 阶段一配置（8类别）
    stage1_config = {
        'path': '../datasets/stage1_ham10000',
        'train': 'images/train',
        'val': 'images/val',
        'nc': 8,
        'names': [
            'normal_skin',  # 0
            'akiec',  # 1
            'bcc',  # 2
            'bkl',  # 3
            'df',  # 4
            'mel',  # 5
            'nv',  # 6
            'vasc'  # 7
        ]
    }

    # 阶段二配置（9类别）
    stage2_config = {
        'path': '../datasets/stage2_pad_ufes_20',
        'train': 'images/train',
        'val': 'images/val',
        'nc': 9,
        'names': [
            'normal_skin',  # 0
            'akiec',  # 1
            'bcc',  # 2
            'bkl',  # 3
            'df',  # 4
            'mel',  # 5
            'nv',  # 6
            'vasc',  # 7
            'scc'  # 8 (新增)
        ]
    }

    # 保存配置文件
    with open('datasets/stage1_ham10000/stage1_ham10000.yaml', 'w') as f:
        yaml.dump(stage1_config, f, default_flow_style=False, sort_keys=False)

    with open('datasets/stage2_pad_ufes_20/stage2_pad_ufes_20.yaml', 'w') as f:
        yaml.dump(stage2_config, f, default_flow_style=False, sort_keys=False)

    print("\nYAML配置文件创建完成:")
    print("  - stage1_ham10000.yaml (8类别)")
    print("  - stage2_pad_ufes_20.yaml (9类别)")


if __name__ == "__main__":
    create_migration_datasets()