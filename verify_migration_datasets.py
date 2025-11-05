import os
import yaml


def verify_migration_datasets():
    """验证迁移学习数据集"""

    print("验证迁移学习数据集...")

    datasets = [
        ('stage1_ham10000', 8),
        ('stage2_pad_ufes_20', 9)
    ]

    for dataset_name, expected_classes in datasets:
        print(f"\n验证 {dataset_name}:")

        # 检查目录结构
        images_train = f'datasets/{dataset_name}/images/train'
        images_val = f'datasets/{dataset_name}/images/val'
        labels_train = f'datasets/{dataset_name}/labels/train'
        labels_val = f'datasets/{dataset_name}/labels/val'

        for dir_path in [images_train, images_val, labels_train, labels_val]:
            if os.path.exists(dir_path):
                file_count = len(os.listdir(dir_path))
                print(f"  ✓ {dir_path}: {file_count} 文件")
            else:
                print(f"  ✗ 缺失目录: {dir_path}")

        # 检查文件匹配
        train_images = set(os.path.splitext(f)[0] for f in os.listdir(images_train)
                           if f.endswith(('.jpg', '.png', '.jpeg')))
        train_labels = set(os.path.splitext(f)[0] for f in os.listdir(labels_train)
                           if f.endswith('.txt'))

        missing_labels = train_images - train_labels
        missing_images = train_labels - train_images

        if missing_labels:
            print(f"  警告: 训练集有 {len(missing_labels)} 张图片缺少标签")
        if missing_images:
            print(f"  警告: 训练集有 {len(missing_images)} 个标签缺少图片")

    print("\n验证完成！")


if __name__ == "__main__":
    verify_migration_datasets()