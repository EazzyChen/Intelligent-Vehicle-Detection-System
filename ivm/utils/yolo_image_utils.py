import os

import cv2
import yaml
from ultralytics import YOLO

# **加载 YAML 配置**
def load_config(file_path="config.yaml"):
    with open(file_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config

config = load_config()


def calculate_iou(boxA, boxB):
    """
    计算两个矩形框的交并比，框格式为 [x_min, y_min, x_max, y_max]
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou


def run_coarse_detection(image, model):
    """
    模拟初略模型检测
    这里返回的检测框格式：[class, confidence, x_min, y_min, x_max, y_max]  coarse_boxes
    实际使用时替换为模型推理代码
    """
    coarse_boxes = []  # 用于存储粗检结果的列表

    results = model(image)
    # 4. 获取检测结果并提取框、类别及置信度
    for result in results:
        boxes = result.boxes.cpu().numpy()
        for box in boxes:
            r = box.xyxy[0].astype(float)  # 强制转换为 float 类型
            cls = int(box.cls[0])
            conf = box.conf[0]

            if conf > 0.4:  # 如果置信度大于 0.4
                # 使用 [class, confidence, x_min, y_min, x_max, y_max]格式
                coarse_boxes.append([cls, conf, r[0], r[1], r[2], r[3]])

    return coarse_boxes



def run_fine_detection(image, model):
    """
    模拟精细模型检测
    同样返回检测框格式：[class, confidence, x_min, y_min, x_max, y_max]
    """
    fine_boxes = []  # 用于存储精细检测结果的列表

    results = model(image)
    # 4. 获取检测结果并提取框、类别及置信度
    for result in results:
        boxes = result.boxes.cpu().numpy()
        for box in boxes:
            r = box.xyxy[0].astype(float)  # 强制转换为 float 类型
            cls = int(box.cls[0])
            conf = box.conf[0]

            if conf > 0.4:  # 如果置信度大于 0.4
                # 使用 [class, confidence, x_min, y_min, x_max, y_max]格式
                fine_boxes.append([cls, conf, r[0], r[1], r[2], r[3]])

    return fine_boxes


def cascade_detection(image, coarse_model, fine_model, iou_threshold=0.3):
    """
    串行检测流程：先用初略模型，再用精细模型，并剔除精细模型中与初略模型重合的检测框
    """
    # 第一步：初略检测
    coarse_boxes = run_coarse_detection(image, coarse_model)
    # print("Final Detections:", coarse_boxes)
    # 第二步：精细检测（可以全图检测，也可以对候选区域检测）
    fine_boxes = run_fine_detection(image, fine_model)
    # print("Fine Detections:", fine_boxes)
    # 过滤精细检测结果中与初略检测结果有较大重叠的框
    filtered_fine_boxes = []
    for fbox in fine_boxes:
        f_rect = fbox[2:]
        overlap = False
        for cbox in coarse_boxes:
            c_rect = cbox[2:]
            if calculate_iou(f_rect, c_rect) > iou_threshold:
                overlap = True
                break
        if not overlap:
            filtered_fine_boxes.append(fbox)

    # 最终结果为初略检测结果加上过滤后的精细检测结果
    final_boxes = coarse_boxes + filtered_fine_boxes
    # print("Final Detections:", final_boxes)
    return final_boxes


def visualize_detections(image, boxes):
    """
    使用cv2.imshow在图像上绘制检测框和标签，并展示结果
    """
    for box in boxes:
        cls, conf, x_min, y_min, x_max, y_max = box
        # print(cls, conf, x_min, y_min, x_max, y_max)

        # 根据不同的类别（种类）绘制检测框和置信度
        if cls == 0:
            label = "car"
            color = (0, 0, 255)  # 红色
        elif cls == 1:
            label = "bus"
            color = (255, 0, 0)  # 蓝色
        elif cls == 2:
            label = "van"
            color = (0, 255, 255)  # 黄色
        elif cls == 3:
            label = "truck"
            color = (255, 255, 0)  # 紫色
        else:
            label = "unknown"
            color = (0, 255, 0)  # 绿色（默认颜色）

        # 绘制检测框（红色）
        cv2.rectangle(image, (int(x_min),int(y_min)), (int(x_max), int(y_max)), color, 2)
        # 在检测框上方写入类别与置信度信息
        cv2.putText(image, f"{label}:{conf:.2f}", (int(x_min), max(int(y_min) - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)



def predict_and_detect_image(image):
    fine_model = YOLO(config["models"]["fine_model"])  # 精细模型
    coarse_model = YOLO(config["models"]["coarse_model"])  # 粗略模型

    # 串行检测：先运行初略模型，再运行精细模型，并融合结果
    final_boxes = cascade_detection(image.copy(), coarse_model, fine_model)

    # 显示最终检测结果
    visualize_detections(image, final_boxes)
    return image


