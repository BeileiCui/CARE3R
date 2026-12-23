import yaml
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

def load_label_info(label_info):
    # 创建ID到颜色的映射字典
    id_to_color = {}
    for item in label_info:
        classid = item['classid']
        color = item['color']
        # 将颜色转换为BGR格式（OpenCV使用BGR）
        id_to_color[classid] = (color[2], color[1], color[0])  # RGB -> BGR

    return label_info, id_to_color

def visualize_segmentation(seg_map, id_to_color, img_file=None, alpha=0.5):
    # 获取分割图的形状
    h, w = seg_map.shape

    # 创建彩色图像
    color_img = np.zeros((h, w, 3), dtype=np.uint8)

    # 将每个类别ID映射到对应的颜色
    for class_id, color in id_to_color.items():
        mask = seg_map == class_id
        color_img[mask] = color

    # 如果提供了原始图像文件，读取并覆盖
    if img_file is not None:
        # 读取原始图像
        original_img = cv2.imread(img_file)
        if original_img is None:
            print(f"警告: 无法读取图像文件 {img_file}，只返回分割可视化")
            return color_img

        # 调整原始图像大小以匹配分割图
        original_img_resized = cv2.resize(original_img, (w, h))

        # 方法2: 逐像素混合
        result = original_img_resized.copy()

        # 创建非背景区域的掩码
        mask = seg_map != 0

        # 只对非背景区域进行混合
        if np.any(mask):
            # 对每个通道分别处理
            for c in range(3):
                # 获取当前通道的掩码区域
                channel_mask = mask
                # 计算混合结果
                blended_channel = (
                    color_img[:, :, c][channel_mask] * alpha +
                    original_img_resized[:, :, c][channel_mask] * (1 - alpha)
                ).astype(np.uint8)

                # 将混合结果放回原位置
                result[:, :, c][channel_mask] = blended_channel

        return result

    return color_img
