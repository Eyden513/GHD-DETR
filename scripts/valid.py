import matplotlib.pyplot as plt
import cv2
import numpy as np
import random

import json
from pathlib import Path


def quick_validate(json_path):
    """快速验证COCO格式基础正确性"""
    json_path = Path(str(json_path).replace("\\", "/"))

    # 1. 能否正常加载
    with open(json_path, 'r', encoding='utf-8') as f:
        coco = json.load(f)

    # 2. 检查顶层字段
    required_keys = ['images', 'annotations', 'categories']
    for key in required_keys:
        assert key in coco, f"缺失关键字段: {key}"

    # 3. 统计数量
    img_count = len(coco['images'])
    ann_count = len(coco['annotations'])
    cat_count = len(coco['categories'])

    print(f"✓ JSON加载成功")
    print(f"  图像数量: {img_count}")
    print(f"  标注数量: {ann_count}")
    print(f"  类别数量: {cat_count}")

    # 4. 检查图像ID唯一性
    img_ids = [img['id'] for img in coco['images']]
    assert len(img_ids) == len(set(img_ids)), "图像ID存在重复！"

    # 5. 检查标注ID唯一性
    ann_ids = [ann['id'] for ann in coco['annotations']]
    assert len(ann_ids) == len(set(ann_ids)), "标注ID存在重复！"

    # 6. 检查类别ID
    cat_ids = [cat['id'] for cat in coco['categories']]
    assert 0 not in cat_ids, "类别ID不应包含0（COCO背景ID为0）"

    print(f"✓ 所有ID唯一性检查通过")
    print(f"✓ 类别ID范围: {min(cat_ids)} ~ {max(cat_ids)}")

    return coco


# 使用
coco = quick_validate(r"F:\Datasets\Second paper\ExDark\coco_annotations.json")


def deep_validate(coco, image_root):
    """深度验证数据一致性"""
    image_root = Path(str(image_root).replace("\\", "/"))

    errors = []
    warnings = []

    # 1. 建立索引
    img_id_to_file = {img['id']: img['file_name'] for img in coco['images']}
    img_id_to_size = {img['id']: (img['width'], img['height']) for img in coco['images']}
    cat_id_to_name = {cat['id']: cat['name'] for cat in coco['categories']}

    # 2. 遍历所有标注进行检查
    for ann in coco['annotations']:
        img_id = ann['image_id']
        cat_id = ann['category_id']
        bbox = ann['bbox']

        # 检查图像ID是否存在
        if img_id not in img_id_to_file:
            errors.append(f"标注{ann['id']}引用了不存在的图像ID: {img_id}")
            continue

        # 检查类别ID是否存在
        if cat_id not in cat_id_to_name:
            errors.append(f"标注{ann['id']}引用了不存在的类别ID: {cat_id}")
            continue

        # 检查bbox格式 [xmin, ymin, width, height]
        if len(bbox) != 4:
            errors.append(f"标注{ann['id']} bbox格式错误: {bbox}")
            continue

        xmin, ymin, width, height = bbox

        # 坐标合法性检查
        if width <= 0 or height <= 0:
            errors.append(f"标注{ann['id']} bbox尺寸非正: w={width}, h={height}")

        img_w, img_h = img_id_to_size[img_id]
        if xmin < 0 or ymin < 0:
            warnings.append(f"标注{ann['id']} 负坐标: x={xmin}, y={ymin}")
        if xmin + width > img_w or ymin + height > img_h:
            warnings.append(f"标注{ann['id']} 越界: bbox={bbox}, 图像尺寸={(img_w, img_h)}")

    # 3. 检查孤立图像（无标注的图像）
    img_ids_with_ann = set(ann['image_id'] for ann in coco['annotations'])
    img_ids_all = set(img_id_to_file.keys())
    isolated_images = img_ids_all - img_ids_with_ann

    print(f"\n=== 深度验证结果 ===")
    print(f"✓ 标注检查完成: {len(coco['annotations'])}条")

    if errors:
        print(f"❌ 致命错误 ({len(errors)}个):")
        for e in errors[:5]:  # 只显示前5个
            print(f"  - {e}")
    else:
        print(f"✓ 无致命错误")

    if warnings:
        print(f"⚠️  警告 ({len(warnings)}个):")
        for w in warnings[:5]:
            print(f"  - {w}")
    else:
        print(f"✓ 无警告")

    print(f"ℹ️  无标注的图像数: {len(isolated_images)} (这是正常的)")

    # 4. 检查图像文件实际存在
    missing_images = []
    for img_info in coco['images']:
        img_path = image_root / img_info['file_name']
        if not img_path.exists():
            missing_images.append(img_info['file_name'])

    if missing_images:
        print(f"❌ 缺失图像文件 ({len(missing_images)}个):")
        print(f"  示例: {missing_images[:3]}")
    else:
        print(f"✓ 所有图像文件均存在")

    return len(errors) == 0, len(warnings), len(isolated_images)


# 使用
is_valid, warn_count, isolated_count = deep_validate(coco, r"F:\Datasets\Second paper\ExDark\images\images")


def visualize_random_samples(coco, image_root, num_samples=5):
    image_root = Path(str(image_root).replace("\\", "/"))

    # 随机选择有标注的图像
    img_ids_with_ann = list(set(ann['image_id'] for ann in coco['annotations']))
    sample_ids = random.sample(img_ids_with_ann, min(num_samples, len(img_ids_with_ann)))

    plt.figure(figsize=(15, 3 * num_samples))

    for i, img_id in enumerate(sample_ids, 1):
        img_info = next(img for img in coco['images'] if img['id'] == img_id)
        img_path = image_root / img_info['file_name']

        # 读取图像
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"❌ 无法读取图像: {img_path}")
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 获取标注
        ann_ids = [ann['id'] for ann in coco['annotations'] if ann['image_id'] == img_id]
        anns = [ann for ann in coco['annotations'] if ann['id'] in ann_ids]

        # 绘制bbox
        for ann in anns:
            bbox = ann['bbox']
            x, y, w, h = [int(v) for v in bbox]
            category_name = next(cat['name'] for cat in coco['categories'] if cat['id'] == ann['category_id'])

            # 画框
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # 写类别名
            cv2.putText(image, category_name, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # 显示
        plt.subplot(num_samples, 1, i)
        plt.imshow(image)
        plt.title(f"Image: {img_info['file_name']} | 标注数: {len(anns)}")
        plt.axis('off')

    plt.tight_layout()
    plt.savefig('validation_samples.png', dpi=150)
    print(f"\n✓ 可视化样本已保存至 validation_samples.png")
    plt.show()

# 使用
visualize_random_samples(coco, r"F:\Datasets\Second paper\ExDark\images\images", num_samples=5)

