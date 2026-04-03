import json
import os
from pathlib import Path
from PIL import Image
import traceback


def kitti_to_coco(kitti_root, image_root, output_json, category_mapping=None):
    """
    将KITTI格式转换为COCO格式（增强版）
    """
    # 修正Windows路径：转换为Path对象时统一用正斜杠
    kitti_root = Path(str(kitti_root).replace("\\", "/"))
    image_root = Path(str(image_root).replace("\\", "/"))

    print(f"标签路径: {kitti_root}")
    print(f"图像路径: {image_root}")
    print(f"输出路径: {output_json}")

    if not kitti_root.exists():
        raise FileNotFoundError(f"标签文件夹不存在: {kitti_root}")
    if not image_root.exists():
        raise FileNotFoundError(f"图像文件夹不存在: {image_root}")

    coco = {"images": [], "annotations": [], "categories": []}

    # 自动发现类别
    if category_mapping is None:
        category_set = set()
        txt_files = list(kitti_root.glob("*.txt"))
        print(f"发现 {len(txt_files)} 个标签文件")

        for txt_file in txt_files:
            try:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) > 0 and not parts[0].startswith("%"):
                            category_set.add(parts[0])
            except Exception as e:
                print(f"读取失败 {txt_file}: {e}")

        category_mapping = {name: idx + 1 for idx, name in enumerate(sorted(category_set))}
        print(f"自动发现类别: {category_mapping}")

    # 构建categories
    for name, cid in category_mapping.items():
        coco["categories"].append({"id": cid, "name": name, "supercategory": name})

    # 查找所有图片（支持更多扩展名和大小写）
    image_extensions = ["*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.png", "*.PNG", "*.bmp", "*.BMP"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(image_root.glob(ext))

    image_files = sorted(list(set(image_files)))  # 去重并排序
    print(f"\n发现 {len(image_files)} 张图像文件")

    # 统计信息
    stats = {
        "total_images": len(image_files),
        "images_with_annotations": 0,
        "images_without_annotations": 0,
        "skipped_labels": 0,
        "total_annotations": 0
    }

    ann_id = 1

    # 处理每张图片
    for img_idx, img_file in enumerate(image_files, start=1):
        if img_idx % 500 == 0:
            print(f"处理进度: {img_idx}/{len(image_files)}")

        # 读取图像尺寸
        try:
            img = Image.open(img_file)
            width, height = img.size
        except Exception as e:
            print(f"读取图像失败 {img_file}: {e}")
            continue

        # 添加到images（即使无标签也保留，符合COCO规范）
        img_info = {
            "id": img_idx,
            "file_name": img_file.name,
            "width": width,
            "height": height
        }
        coco["images"].append(img_info)

        # 查找标签文件
        txt_file = kitti_root / f"{img_file.stem}.txt"
        has_annotations = False

        if txt_file.exists():
            try:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    for line_num, line in enumerate(f, 1):
                        parts = line.strip().split()
                        if len(parts) == 0 or parts[0].startswith("%"):
                            continue

                        category_name = parts[0]
                        if category_name not in category_mapping:
                            print(f"跳过未知类别 '{category_name}' 在 {txt_file}:{line_num}")
                            stats["skipped_labels"] += 1
                            continue

                        # 提取bbox: xmin, ymin, xmax, ymax (KITTI格式)
                        try:
                            xmin, ymin, xmax, ymax = map(float, parts[4:8])
                            bbox_width = xmax - xmin
                            bbox_height = ymax - ymin

                            # 边界检查
                            if bbox_width <= 0 or bbox_height <= 0:
                                print(f"警告: 无效bbox尺寸 在 {txt_file}:{line_num}")
                                continue

                            coco["annotations"].append({
                                "id": ann_id,
                                "image_id": img_idx,
                                "category_id": category_mapping[category_name],
                                "bbox": [xmin, ymin, bbox_width, bbox_height],
                                "area": bbox_width * bbox_height,
                                "iscrowd": 0,
                                "segmentation": []
                            })
                            ann_id += 1
                            has_annotations = True
                            stats["total_annotations"] += 1
                        except ValueError:
                            print(f"解析bbox失败 在 {txt_file}:{line_num}: {parts[4:8]}")
                            continue
            except Exception as e:
                print(f"读取标签文件失败 {txt_file}: {e}")
                traceback.print_exc()

        if has_annotations:
            stats["images_with_annotations"] += 1
        else:
            stats["images_without_annotations"] += 1

    # 保存JSON
    output_path = Path(str(output_json).replace("\\", "/"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(coco, f, indent=2, ensure_ascii=False)

    # 打印统计
    print("\n" + "=" * 50)
    print("转换完成！统计信息:")
    print(f"  总图像数: {stats['total_images']}")
    print(f"  有标注的图像: {stats['images_with_annotations']}")
    print(f"  无标注的图像: {stats['images_without_annotations']}")
    print(f"  总标注数: {stats['total_annotations']}")
    print(f"  跳过的未知类别: {stats['skipped_labels']}")
    print(f"  类别映射: {category_mapping}")
    print(f"结果已保存至: {output_path}")
    print("=" * 50)


# ==================== 使用示例 ====================

if __name__ == "__main__":
    # 使用原始字符串(r"")或正斜杠避免转义
    KITTI_LABELS = r"F:\Datasets\Second paper\ExDark\coco\labels\test"
    IMAGE_DIR = r"F:\Datasets\Second paper\ExDark\coco\images\test"
    OUTPUT_COCO = r"F:\Datasets\Second paper\ExDark\coco\labels\test.json"

    # 确保类别映射正确（如果手动定义）
    MY_CATEGORIES = {
        "Bicycle": 1, "Boat": 2, "Bottle": 3, "Bus": 4, "Car": 5,
        "Cat": 6, "Chari": 7, "Cup": 8, "Dog": 9, "Motorbike": 10,
        "People": 11, "Table": 12,
    }

    kitti_to_coco(
        kitti_root=KITTI_LABELS,
        image_root=IMAGE_DIR,
        output_json=OUTPUT_COCO,
        category_mapping=MY_CATEGORIES
    )