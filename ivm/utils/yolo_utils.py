import threading
import time
from dataclasses import dataclass
from typing import NamedTuple, Optional, List
import numpy as np
import pytz
import yaml
from io import BytesIO
import datetime
from django.utils import timezone
from ultralytics import YOLO
from ivm.models import Camera, VehicleDetection, VehicleWarningImage
from ivm.utils.build import BuildNet
from ivm.utils.minio_utils import minio_client, minio_endpoint
from ivm.utils.redis_utils import redis_client
from utils.inference import inference_model, init_model
from utils.train_utils import get_info, file2dict
from celery import shared_task

#  定义结构化数据类型  轨迹点
class TrajectoryPoint(NamedTuple):
    """单个轨迹点的结构化存储"""
    x: float
    y: float

# 定义视频中车辆轨迹完整结构存储的数据
@dataclass
class VehicleRecord:
    """车辆完整信息的结构化存储"""
    track_id: int
    vehicle_class: int
    confidence: float
    speed: float
    first_seen: float  # 首次出现时间戳
    last_seen: float   # 最后消失时间戳
    trajectory: List[TrajectoryPoint]  #轨迹
    is_static: bool = False
    static_start_time: Optional[float] = None  # 静止开始时间
    last_moving_time: Optional[float] = None  # 最后移动时间

def vehicle_class(cls):
    if cls == 0:
        return "car"
    elif cls == 1:
        return "bus"
    elif cls == 2:
        return "van"
    elif cls == 3:
        return "truck"
    elif cls == 4:
        return "tanker"
    elif cls == 5:
        return "construction_car"
    elif cls == 6:
        return "trailer"

# **加载 YAML 配置**
def load_config(file_path="config.yaml"):
    with open(file_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


config = load_config()
# **初始化模型**
fine_model = YOLO(config["models"]["fine_model"])  # 精细模型
coarse_model = YOLO(config["models"]["coarse_model"])  # 粗略模型

# ** 初始化车辆分类模型 **
car_map = config["data"]["car_classes_map"]
car_cls_config = config["data"]["car_config"]
car_classes_names, car_label_names = get_info(car_map)
# 初始化车辆分类模型
car_model_cfg, car_train_pipeline, car_val_pipeline,car_data_cfg, car_lr_config, car_optimizer_cfg = file2dict(car_cls_config)
car_model = BuildNet(car_model_cfg)
car_model = init_model(car_model, car_data_cfg, device='cpu', mode='eval')


# **参数变量**
coarse_yolo_threshold = config["yolo_thresholds"]["coarse"]  # 初略模型置信度阈值
fine_yolo_threshold = config["yolo_thresholds"]["fine"]  # 精细模型置信度阈值
scale_coe = config["scale_coefficient"]  # 监控范围缩放系数（米/像素）

# **场景检测时间间隔**
scene_check_interval = config["scene_detection"]["check_interval"]  # 每 1 秒检测一次场景


# **  IOU融合框  阈值 **
iou_threshold = config["IOU"]["iou_threshold"]

# ** 判断静止 **
history_length = config["vehicle_status"]["history_length"]  # 过去 5 帧
speed_thresh = config["vehicle_status"]["speed_thresh"]  # 速度阈值 判断是否静止  0.5
static_time_threshold = config["vehicle_status"]["static_time_threshold"]  # 静止持续时间 默认一分钟 就报警

# ** 存储车辆阈值
pointCountThreshold = config["store"]["pointCountThreshold"]  # 车辆持续出现坐标个数阈值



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


def run_coarse_detection(image,model, coarse_yolo_threshold=0.4, roi_image=None):
    """
    模拟初略模型检测
    这里返回的检测框格式：[class, confidence, x_min, y_min, x_max, y_max]  coarse_boxes
    实际使用时替换为模型推理代码
    """
    if roi_image is None:
        roi_image = image  # 如果未提供 ROI 图像，则使用原始图像

    coarse_boxes = []  # 用于存储粗检结果的列表
    # raw_detections.append(([x1, y1, w, h], conf, cls))

    #检测感兴趣区域，并且把结果绘制到原图像
    results = model(roi_image,verbose=False)
    # 4. 获取检测结果并提取框、类别及置信度
    for result in results:
        boxes = result.boxes.cpu().numpy()
        for box in boxes:
            r = box.xyxy[0].astype(float)  # 强制转换为 float 类型
            cls = int(box.cls[0])
            conf = box.conf[0]

            if conf > coarse_yolo_threshold:  # 如果置信度大于 0.4
                # 使用 ([x1, y1, w, h], conf, cls)格式
                x1, y1, x2, y2 = r
                w = x2 - x1
                h = y2 - y1
                # 将每个检测框存入 raw_detections 列表
                coarse_boxes.append(([x1, y1, w, h], conf, cls))
                # coarse_boxes.append([cls, conf, r[0], r[1], r[2], r[3]])

    return coarse_boxes


def run_fine_detection(image, model, fine_yolo_threshold=0.5 , roi_image=None):
    """
    模拟精细模型检测
    同样返回检测框格式：[class, confidence, x_min, y_min, x_max, y_max]
    """
    if roi_image is None:
        roi_image = image  # 如果未提供 ROI 图像，则使用原始图像

    fine_boxes = []  # 用于存储精细检测结果的列表

    results = model(roi_image,verbose=False)
    # 4. 获取检测结果并提取框、类别及置信度
    for result in results:
        boxes = result.boxes.cpu().numpy()
        for box in boxes:
            r = box.xyxy[0].astype(float)  # 强制转换为 float 类型
            cls = int(box.cls[0])
            conf = box.conf[0]

            if conf > fine_yolo_threshold:  # 如果置信度大于 0.4
                # 使用 [class, confidence, x_min, y_min, x_max, y_max]格式
                # fine_boxes.append([cls, conf, r[0], r[1], r[2], r[3]])
                # 使用 ([x1, y1, w, h], conf, cls)格式
                x1, y1, x2, y2 = r
                w = x2 - x1
                h = y2 - y1
                # 将每个检测框存入 raw_detections 列表
                fine_boxes.append(([x1, y1, w, h], conf, cls))

    return fine_boxes


def cascade_detection(coarse_boxes, fine_boxes, iou_threshold=0.3):
    """
    串行检测流程：先用初略模型，再用精细模型，并剔除精细模型中与初略模型重合的检测框
    """
    filtered_fine_boxes = []
    for fbox in fine_boxes:
        # 获得fbox矩形位置  fine_boxes.append(([x1, y1, w, h], conf, cls))
        f_rect = fbox[0]

        # f_rect_xyxy更换格式为[x_min, y_min, x_max, y_max]
        f_rect_xyxy = [f_rect[0], f_rect[1], f_rect[0]+f_rect[2], f_rect[1]+f_rect[3]]
        overlap = False
        for cbox in coarse_boxes:
            c_rect = cbox[0]
            # c_rect_xyxy更换格式为[x_min, y_min, x_max, y_max]
            c_rect_xyxy = [c_rect[0], c_rect[1], c_rect[0]+c_rect[2], c_rect[1]+c_rect[3]]
            if calculate_iou(f_rect_xyxy, c_rect_xyxy) > iou_threshold:
                overlap = True
                break
        if not overlap:
            filtered_fine_boxes.append(fbox)

    # 最终结果为初略检测结果加上过滤后的精细检测结果
    final_boxes = coarse_boxes + filtered_fine_boxes
    # print("Final Detections:", final_boxes)
    return final_boxes

#  车辆状态参数计算函数

def compute_speed(track_history, fps, scale_factor=1.0):
    """
    计算目标的运动速度
    :param track_history: 目标的历史轨迹 [(x1, y1), (x2, y2), ...]
    :param fps: 视频的帧率
    :param scale_factor: 像素到真实距离的换算系数（如果有）
    :return: 速度（像素/秒 或 真实单位/秒）
    """
    if len(track_history) < 2:
        return 0  # 轨迹太短，无法计算速度

    # 计算两帧之间的欧几里得距离
    x1, y1 = track_history[-2]
    x2, y2 = track_history[-1]
    distance = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    # 计算速度
    speed = (distance * scale_factor) / (1 / fps)
    return speed


def is_stationary(track_history, fps, speed_threshold=0.5, stationary_frames=5):
    """
    判断目标是否静止
    :param track_history: 目标的历史轨迹
    :param fps: 帧率
    :param speed_threshold: 静止判定阈值（像素/秒）
    :param stationary_frames: 连续多少帧速度低于阈值才算静止
    :return: True / False
    """
    if len(track_history) < stationary_frames:
        return False  # 轨迹不足，不判定静止

    # 计算最近 stationary_frames 帧的平均速度
    speeds = [
        compute_speed(track_history[i:i + 2], fps)
        for i in range(-stationary_frames, -1)
    ]

    return all(speed < speed_threshold for speed in speeds)

def calculate_static_status( frame, record, history_length=5, speed_thresh=0.5):
    """
    根据速度均值滤波计算车辆是否静止。

    参数：
        track_id (int): 跟踪目标的 ID。
        track_info (dict): 跟踪信息字典，包含轨迹信息。
        x1 (int): 检测框的左上角 x 坐标。
        y1 (int): 检测框的左上角 y 坐标。
        frame (numpy.ndarray): 当前帧图像。
        history_length (int): 用于计算速度的历史帧数。
        speed_thresh (float): 判断静止的速度阈值。

    返回：
        bool: True 表示车辆静止，False 表示车辆移动。
    """
    if len(record.trajectory) > history_length:
        traj = np.array(record.trajectory[-history_length:])
        distances = np.sqrt(np.sum(np.diff(traj, axis=0) ** 2, axis=1))
        avg_speed = np.mean(distances)

        if avg_speed < speed_thresh:
            record.is_static=True
            cv2.putText(frame, f'Static ID {record.track_id}', (int(record.trajectory[-1].x), int(record.trajectory[-1].y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            return True
        else:
            record.is_static = False
            return False
    else:
        # 如果轨迹长度不够，无法判断，默认返回False
        return False



# 计算平均速度，从开始坐标到结束坐标

# 计算平均速度，从开始坐标到结束坐标
def calculate_average_speed(record, duration, scale_coe=0.2):
    """
    计算平均速度
    :param track_info: 轨迹信息
    :param track_id: 轨迹ID
    :param scale_coe: 像素到真实距离的换算系数（如果有）
    :return: 平均速度（像素/秒 或 真实单位/秒）
    """
    if len(record.trajectory) < 2:
        return 0.0

        # 取首尾两个点计算
    start_point = record.trajectory[0]
    end_point = record.trajectory[-1]

    # 计算位移（需根据实际坐标单位调整）
    distance = ((end_point.x - start_point.x) ** 2 +
                (end_point.y - start_point.y) ** 2) ** 0.5

    speed = distance * scale_coe / duration
    return speed

# 图像画函数
import cv2
def draw_rect(frame, track_id, cls, x1, y1, w, h):
    # 根据不同的类别（种类）绘制预测框和 ID
    if cls == 0: # car
        classes = "car"
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), (0, 0, 255), 2)  # 颜色是红色
        cv2.putText(frame, f'ID {track_id} cls:{classes}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 1)
    elif cls == 1: # bus
        classes = "bus"
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), (255, 0, 0), 2)  # 颜色是蓝色
        cv2.putText(frame, f'ID {track_id} cls:{classes}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 0, 0), 1)
    elif cls == 2:  # van
        classes = "van"
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), (0, 255, 255), 2)  # 颜色是黄色
        cv2.putText(frame, f'ID {track_id} cls:{classes}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 1)
    elif cls == 3: # truck
        classes = "truck"
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), (255, 255, 0), 2)  # 颜色是紫色
        cv2.putText(frame, f'ID {track_id} cls:{classes}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 0), 1)
    elif cls == 4: # tanker
        classes = "tanker"
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), (0, 0, 0), 2)  # 颜色是黑色
        cv2.putText(frame, f'ID {track_id} cls:{classes}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 0, 255), 1)
    elif cls == 5: # 工程车
        classes = "construction_car"
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), (0, 0, 0), 2)  # 颜色是黑色
        cv2.putText(frame, f'ID {track_id} cls:{classes}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 0, 255), 1)
    elif cls == 6: # 大挂车
        classes = "trailer"
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), (0, 0, 0), 2)  # 颜色是黑色
        cv2.putText(frame, f'ID {track_id} cls:{classes}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 0, 255), 1)

# def draw_rect(frame, track_id, cls, x1, y1, w, h):
#     # 根据不同的类别（种类）绘制预测框和 ID
#     if cls == 0:
#         color = (0, 0, 255)  # 颜色是红色
#     elif cls == 1:
#         color = (255, 0, 0)  # 颜色是蓝色
#     elif cls == 2:
#         color = (0, 255, 255)  # 颜色是黄色
#     elif cls == 3:
#         color = (255, 255, 0)  # 颜色是紫色
#     else:
#         color = (255, 255, 255)  # 默认颜色为白色
#
#     cv2.rectangle(frame, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color, 2)
#     cv2.putText(frame, f'ID {track_id}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 1)
#     # 获取车辆类别
#     vehicle_type = vehicle_class(cls)
#     # 在 ID 下方显示车辆类别，字体大小调整为 0.6
#     cv2.putText(frame, vehicle_type, (int(x1), int(y1) - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

def draw_trajectory(frame, record, max_length: int = 10,
    static_color: tuple = (0, 0, 255),  # 红色表示静止
    moving_color: tuple = (0, 255, 0))->None:

    if len(record.trajectory) < 2:
        return

        # 动态调整显示长度
    display_points = record.trajectory[-max_length:]

    # 根据车辆静止或者运动状态选择颜色
    line_color = moving_color
    # line_color = static_color if record.is_static else moving_color

    # 转换为绘图坐标
    points = [(int(p.x), int(p.y)) for p in display_points]

    # 使用polylines优化绘制效率
    if len(points) >= 2:
        cv2.polylines(frame, [np.array(points)], False, line_color, thickness=2)

    # # 绘制状态标记
    # if record.is_static and len(points) > 0:
    #     cv2.putText(frame, f"Static ID:{record.track_id}",
    #                 (points[-1][0] + 10, points[-1][1]),
    #                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, static_color, 2)

# 监控场景状况检测
def scene_analysis(frame,lock,shared_results):
    """
    场景分析线程，检测白天/夜晚和交通拥堵情况
    """

    # 场景检测：基于亮度估计白天/夜晚  基于多种特征  1. 亮度   2. 小cnn模型  3. 时间
    # 判断白天or晚上
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    avg_brightness = np.mean(gray_frame)
    scene_status = "night" if avg_brightness < 50 else "day"

    # 计算车辆密度（用于判断拥堵）   结合多种因素
    # 判断交通密度    融合算法
    total_pixels = frame.shape[0] * frame.shape[1]
    vehicle_pixels = sum([w * h for _, _, w, h, _ in shared_results["coarse_boxes"]])
    traffic_density = vehicle_pixels / total_pixels
    traffic_status = "congested" if traffic_density > 0.05 else "normal"

    # 线程锁防止线程修改变量，造成误读脏读
    with lock:
        shared_results["scene_status"] = scene_status
        shared_results["traffic_status"] = traffic_status

@shared_task(bind=True)
def save_vehicle_warning(self,vehicle_detection_id,warning_type,frame_bytes):
    """
    保存警告信息到数据库,上传报警图片到minio
    """
    try:
        vehicle_detection = VehicleDetection.objects.get(id=vehicle_detection_id)
        vehicle_id = vehicle_detection.vehicle_id
        camera_id = vehicle_detection.camera.id
        bucket_name = 'ivm'
        file_name = f'camera/{camera_id}/vehicle_warning/编号{vehicle_id}{warning_type}警告.jpg'


        minio_client.put_object(
            bucket_name=bucket_name,
            object_name=file_name,
            data=BytesIO(frame_bytes),
            length=len(frame_bytes),
            content_type='image/jpeg'
        )
        image_url = f"http://{minio_endpoint}/ivm/{file_name}"
        vehicle_warning_image = VehicleWarningImage(
            vehicle_detection = vehicle_detection,
            warning_type = warning_type,
            image_url = image_url
        )
        vehicle_warning_image.save()

        print(f"Successfully saved vehicle warning for vehicle_id {vehicle_id}")

    except Exception as e:
        print(f"Failed to save vehicle warning: {e}")

# """更新车辆静止状态与时间标记"""
def update_static_status(record,track_id,camera_id):
    """更新车辆静止状态与时间标记"""
    current_time=time.time()
    is_static_warning = False
    if record.is_static==True and record.static_start_time is None:
        # 首次进入静止状态
        record.static_start_time = current_time
        record.last_moving_time = None
    elif record.is_static==True and current_time - record.static_start_time > static_time_threshold:
        # 判定为静止警告
        is_static_warning = True
        # 是否需要恢复逻辑
        record.is_static=False
        record.static_start_time = None
        record.last_moving_time = None
    elif not record.is_static:
        # 车辆移动时重置计时
        if record.static_start_time is not None:
            record.static_start_time = None
            record.last_moving_time = None

    if is_static_warning:
        # 保存车辆静止警告信息到数据库
        try:

            camera = Camera.objects.get(id=camera_id)  # 获取相机实例
            vehicle_type = vehicle_class(record.vehicle_class)

            vehicle_detection = VehicleDetection(
                vehicle_appearance_time=None,
                vehicle_disappearance_time=None,
                camera=camera,
                vehicle_id=track_id,
                vehicle_type=vehicle_type,
                confidence=record.confidence,
                speed=0,
                abnormal_status=False  # 默认为 False
            )
            vehicle_detection.save()  # 保存到数据库
            vehicle_detection_id = vehicle_detection.id
            # 从redis获取该车
            vehicle_frame_bytes = redis_client.get(f'vehicle_frame_{track_id}')
            if vehicle_frame_bytes:
                vehicle_frame_np = np.frombuffer(vehicle_frame_bytes, np.uint8)
                vehicle_frame = cv2.imdecode(vehicle_frame_np, cv2.IMREAD_COLOR)
                save_vehicle_warning.delay(vehicle_detection_id, VehicleWarningImage.WarningType.Car_Stop,
                                     vehicle_frame_bytes)
            redis_client.delete(f'vehicle_frame_{track_id}')
            print(f"成功保存异常停车车辆警告记录:车辆编号{track_id}")
        except Exception as e:
            print(f"保存异常停车车辆异常: {e}")
            return
    else:
        return


def fine_classification(final_boxes, frame, car_model, car_val_pipeline, car_classes_names, car_label_names):
    new_boxes = []
    H, W, _ = frame.shape  # 获取原始图片尺寸 (高, 宽, 通道数)

    for box in final_boxes:
        (x1, y1, w, h),conf,cls = box

        # 如果是 truck(0)、tanker(1)、construction_vehicle(2)，则跳过细分类
        if cls in [0, 1, 2]:
            new_boxes.append(([x1, y1, w, h], conf, cls))  # 细分类同主类别
            continue
        else:


            padding = 10
            x_min = max(0, x1 - padding)  # 左侧扩展
            y_min = max(0, y1 - padding)  # 上侧扩展
            x_max = min(W, x1+w + padding)  # 右侧扩展
            y_max = min(H, y1+h + padding)  # 下侧扩展
            # 确保切片索引为整数
            y_min = int(y_min)
            y_max = int(y_max)
            x_min = int(x_min)
            x_max = int(x_max)

            # **使用 NumPy 直接裁剪**
            cropped_img = frame[y_min:y_max, x_min:x_max]  # (H, W, C)
            #print(cropped_img.shape)
            # cv2.imwrite(f'test_images/ Tanker{count}.jpg', cropped_img)
            # 读取 'test_images/ 1.jpg'路线图片

            # 进行分类
            result = inference_model(car_model, cropped_img, car_val_pipeline, car_classes_names, car_label_names)
            # {'pred_label': 1, 'pred_score': 0.9509375095367432, 'pred_class': 'tanker'}
            #print(result)
            cls = result['pred_label']+3
            # 更新类别
            new_boxes.append(([x1, y1, w, h], conf, cls))
    return new_boxes

#帧可视化
# ... existing code ...
def visualize_detections(frame, deepsort, track_info,shared_results,camera_id):
    """
    目标检测结果可视化，并进行DeepSORT目标跟踪
    frame(numpy.ndarray): 当前视频帧的图像数据，类型为OpenCV对象。
    boxes(list of tuples): 检测到的目标框列表，每个元素是一个包含左上角坐标(x, y)和宽高(w, h)和cls conf的的列表。
    deepsort(DeepSort): DeepSORT跟踪器对象，用于目标跟踪。
    track_info(dict): 存储每个跟踪目标信息的字典，键为目标ID，值是一个包含类别、置信度、轨迹和时间戳的字典。
    csv_file(file object): 用于写入跟踪目标信息的CSV文件对象。
    """
    # 级联融合检测框
    final_boxes = cascade_detection(shared_results["coarse_boxes"], shared_results["fine_boxes"], iou_threshold)
    final_boxes = fine_classification(final_boxes, frame, car_model, car_val_pipeline, car_classes_names,
                                        car_label_names)
    is_static_warning = False
    if len(final_boxes) > 0:
        tracks = deepsort.update_tracks(final_boxes, frame=frame)
        #当前车辆数量
        current_vehicle_count = len(tracks)

        for track in tracks:
            # 过滤掉未确认或长时间未更新的目标,否则会出现预测框一直存在情况
            if not track.is_confirmed() or track.time_since_update > 1:
                continue

            # 获取 Track 对象中的位置和 ID  conf and cls
            x1, y1, w, h = track.to_tlwh()
            track_id = track.track_id
            conf = track.get_det_conf() or 0.0
            cls = track.get_det_class()

            if cls>=3:
                is_special = True

            center_x, center_y = x1 + w / 2, y1 + h / 2

            # 更新track_info字典
            # 更新规则
            # 1. 如果目标ID不在track_info字典中，则创建一个包含目标ID、类别、置信度、起始时间、 轨迹和的字典。
            # 2. 如果置信度升高，则更新类别类别和置信度。
            if track_id not in track_info:
                try:
                    track_info[track_id] = VehicleRecord(
                        track_id=track_id,
                        vehicle_class=cls,
                        confidence=conf,
                        speed=0,
                        trajectory=[],
                        first_seen=time.time(),
                        last_seen=0
                    )
                except Exception as e:
                    print(f"Error creating VehicleRecord: {e}")
                    continue

            # 更新轨迹点
            current_point = TrajectoryPoint(
                x=center_x,  # 假设有中心坐标
                y=center_y
            )
            track_info[track_id].trajectory.append(current_point)
            if conf > track_info[track_id].confidence:
                track_info[track_id].confidence = conf
                track_info[track_id].vehicle_class = cls

            # 根据速度均值滤波计算是否stop
            # history_length  # 过去 5 帧
            # speed_thresh  # 速度阈值 判断是否静止
            # 计算当前车辆的速度状态
            #calculate_static_status(frame, track_info[track_id], history_length, speed_thresh)
            # 更新车辆禁止状态，并且对于超过时间的车辆进行存储
            #update_static_status(track_info[track_id],track_id,camera_id)

            # # 绘制轨迹拖尾
            draw_trajectory(frame, track_info[track_id])
            # # 根据不同的类别（种类）绘制预测框和 ID
            draw_rect(frame, track_id, cls, x1, y1, w, h)

            #将其图片暂存到Redis
            if redis_client.get(f'vehicle_frame_{track_id}') is None:
                #裁剪
                #vehicle_frame = frame[int(y1):int(y1 + h), int(x1):int(x1 + w)]
                #不裁剪
                vehicle_frame = frame
                _, buffer = cv2.imencode('.jpg', vehicle_frame)
                redis_client.set(f'vehicle_frame_{track_id}', buffer.tobytes())
                redis_client.expire(f'vehicle_frame_{track_id}', 30) # 设置过期时间为30秒

            # if is_stop:
            #     # 从redis获取该车
            #     vehicle_frame_bytes = redis_client.get(f'vehicle_frame_{track_id}')
            #     if vehicle_frame_bytes:
            #         vehicle_frame_np = np.frombuffer(vehicle_frame_bytes, np.uint8)
            #         vehicle_frame = cv2.imdecode(vehicle_frame_np, cv2.IMREAD_COLOR)
            #         save_vehicle_warning(track_id, VehicleWarningImage.WarningType.Car_Stop, vehicle_frame)
            #     redis_client.delete(f'vehicle_frame_{track_id}')

        # 存储车辆策略
        for track_id in list(track_info.keys()):
            if track_id not in [track.track_id for track in tracks]:
                is_over_speed = False
                is_special = False
                record = track_info[track_id]
                # 规则1: 过滤点数不足的轨迹
                if len(record.trajectory) < pointCountThreshold:
                    del track_info[track_id]
                    continue

                # 计算间隔时间
                current_timestamp = time.time()
                duration = current_timestamp - track_info[track_id].first_seen
                # 计算该车辆iD整个轨迹的平均速度

                speed = calculate_average_speed(record, duration, scale_coe) * 3.6
                # 重新赋值
                record.last_seen = current_timestamp
                record.speed = speed

                print(f"{track_id}车辆速度为：{speed} km/h")

                # 写入数据库
                try:
                    # 获取东八区时区对象
                    tz = pytz.timezone('Asia/Shanghai')
                    # 将时间戳转换为东八区时间
                    appearance_time = timezone.datetime.fromtimestamp(track_info[track_id].first_seen, tz=tz)
                    disappearance_time = timezone.datetime.fromtimestamp(current_timestamp, tz=tz)
                    camera = Camera.objects.get(id=camera_id)  # 获取相机实例
                    vehicle_type = vehicle_class(track_info[track_id].vehicle_class)
                    print(vehicle_type)
                    speed_limit = camera.speed_limit
                    # 判断是否为特殊车辆,这里把truck也算在内了。
                    if track_info[track_id].vehicle_class >= 3:
                        is_special = True
                    # 判断是否超速
                    if speed > speed_limit:
                        is_over_speed = True
                    vehicle_detection = VehicleDetection(
                        vehicle_appearance_time=appearance_time,
                        vehicle_disappearance_time=disappearance_time,
                        camera=camera,
                        vehicle_id=track_id,
                        vehicle_type=vehicle_type,
                        confidence=track_info[track_id].confidence,
                        speed=speed,
                        abnormal_status=False  # 默认为 False
                    )
                    vehicle_detection.save()  # 保存到数据库
                    vehicle_detection_id = vehicle_detection.id
                    # 超速报警记录
                    if is_over_speed:
                        # 从redis获取该车
                        vehicle_frame_bytes = redis_client.get(f'vehicle_frame_{track_id}')
                        if vehicle_frame_bytes:
                            vehicle_frame_np = np.frombuffer(vehicle_frame_bytes, np.uint8)
                            vehicle_frame = cv2.imdecode(vehicle_frame_np, cv2.IMREAD_COLOR)
                            save_vehicle_warning.delay(vehicle_detection_id, VehicleWarningImage.WarningType.Car_OverSpeed, vehicle_frame_bytes)
                            redis_client.delete(f'vehicle_frame_{track_id}')
                            print(f"成功保存超速车辆警告记录:车辆编号{track_id}")
                    # 危险/特殊车辆预警存储
                    if is_special:
                        # 从redis获取该车
                        vehicle_frame_bytes = redis_client.get(f'vehicle_frame_{track_id}')
                        if vehicle_frame_bytes:
                            vehicle_frame_np = np.frombuffer(vehicle_frame_bytes, np.uint8)
                            vehicle_frame = cv2.imdecode(vehicle_frame_np, cv2.IMREAD_COLOR)
                            save_vehicle_warning.delay(vehicle_detection_id, VehicleWarningImage.WarningType.Car_Special,
                                                 vehicle_frame_bytes)
                        redis_client.delete(f'vehicle_frame_{track_id}')
                        print(f"成功保存特殊车辆警告记录:车辆编号{track_id}")
                    print(f"Successfully saved vehicle detection record for track_id {track_id}")
                except Camera.DoesNotExist:
                    print(f"Camera with id {camera_id} does not exist.")
                except Exception as e:
                    import traceback
                    print(f"Failed to save vehicle detection record for track_id {track_id}: {e}")
                    print(traceback.format_exc())
                finally:
                    # 删除已经消失的车辆
                    del track_info[track_id]
                    redis_client.delete(f'vehicle_frame_{track_id}')

                # # 写入文件csv数据  格式  ID, class, confidence, speed,出现时间戳，消失时间, trajectory
                # # 写入CSV（结构化字段）
                # csv_row = [
                #     record.track_id,
                #     record.vehicle_class,
                #     record.confidence,
                #     record.speed,
                #     record.first_seen,
                #     record.last_seen,
                #     ";".join(f"{p.x},{p.y}" for p in record.trajectory)
                # ]


#视频检测任务的可视化，去掉报警模块和车辆写入模块
#写入视频检测数据
def visualize_detections_video(frame, deepsort, track_info,shared_results,video_result):
    """
    目标检测结果可视化，并进行DeepSORT目标跟踪
    frame(numpy.ndarray): 当前视频帧的图像数据，类型为OpenCV对象。
    boxes(list of tuples): 检测到的目标框列表，每个元素是一个包含左上角坐标(x, y)和宽高(w, h)和cls conf的的列表。
    deepsort(DeepSort): DeepSORT跟踪器对象，用于目标跟踪。
    track_info(dict): 存储每个跟踪目标信息的字典，键为目标ID，值是一个包含类别、置信度、轨迹和时间戳的字典。
    csv_file(file object): 用于写入跟踪目标信息的CSV文件对象。
    video_result:存储视频检测结果的字典
    """
    # 级联融合检测框
    final_boxes = cascade_detection(shared_results["coarse_boxes"], shared_results["fine_boxes"], iou_threshold)

    if len(final_boxes) > 0:
        tracks = deepsort.update_tracks(final_boxes, frame=frame)

        for track in tracks:
            # 过滤掉未确认或长时间未更新的目标,否则会出现预测框一直存在情况
            if not track.is_confirmed() or track.time_since_update > 1:
                continue

            # 获取 Track 对象中的位置和 ID  conf and cls
            x1, y1, w, h = track.to_tlwh()
            track_id = track.track_id
            conf = track.get_det_conf() or 0.0
            cls = track.get_det_class()
            center_x, center_y = x1 + w / 2, y1 + h / 2

            # 更新track_info字典
            # 更新规则
            # 1. 如果目标ID不在track_info字典中，则创建一个包含目标ID、类别、置信度、起始时间、 轨迹和的字典。
            # 2. 如果置信度升高，则更新类别类别和置信度。
            if track_id not in track_info:
                # track_info[track_id] = {'class': cls, 'confidence': conf, 'trajectory': [], 'timestamp': time.time(), 'static': False}
                track_info[track_id] = VehicleRecord(
                    track_id=track_id,
                    vehicle_class=cls,
                    confidence=conf,
                    speed=0,
                    trajectory=[],
                    first_seen=time.time(),
                    last_seen=0
                )

            # 更新轨迹点
            current_point = TrajectoryPoint(
                x=center_x,  # 假设有中心坐标
                y=center_y
            )
            track_info[track_id].trajectory.append(current_point)
            if conf > track_info[track_id].confidence:
                track_info[track_id].confidence = conf
                track_info[track_id].vehicle_class = cls

            # # 绘制轨迹拖尾
            draw_trajectory(frame, track_info[track_id])
            # # 根据不同的类别（种类）绘制预测框和 ID
            draw_rect(frame, track_id, cls, x1, y1, w, h)

        # 存储视频检测结果

        for track_id in list(track_info.keys()):
            if track_id not in [track.track_id for track in tracks]:
                record = track_info[track_id]
                # 规则1: 过滤点数不足的轨迹
                if len(record.trajectory) < pointCountThreshold:
                    del track_info[track_id]
                    continue
                # 计算间隔时间
                current_timestamp = time.time()
                duration = current_timestamp - track_info[track_id].first_seen
                # 计算该车辆iD整个轨迹的平均速度
                speed = calculate_average_speed(record, duration, scale_coe) * 3.6
                # 重新赋值
                record.last_seen = current_timestamp
                record.speed = speed
                print(f"{track_id}车辆类型为{track_info[track_id].vehicle_class}速度为：{speed} km/h")

                #计算各种类型车辆数量
                if track_info[track_id].vehicle_class == 0:
                    video_result["car_count"] = video_result["car_count"] + 1
                elif track_info[track_id].vehicle_class == 1:
                    video_result["bus_count"] = video_result["bus_count"] + 1
                elif track_info[track_id].vehicle_class == 2:
                    video_result["van_count"] = video_result["van_count"] + 1
                elif track_info[track_id].vehicle_class == 3:
                    video_result["truck_count"] = video_result["truck_count"] + 1
                elif track_info[track_id].vehicle_class >3:
                    video_result["dangerous_vehicle_count"] = video_result["dangerous_vehicle_count"] + 1
                video_result["total_vehicle_count"] = video_result["total_vehicle_count"] + 1
                #记得在task里面除车辆数
                video_result["average_speed"] = video_result["average_speed"] + speed



                #删除已经消失的车辆
                del track_info[track_id]




#绘制坐标轴(测试用
def draw_axes(_img,_height,_width):
    img_ = _img
    height_ = _height
    width_ = _width
    # 绘制X轴（在图像上方）
    cv2.line(img_, (0, 0), (width_ - 1, 0), (0, 0, 255), 2)  # 绘制水平直线
    for x in range(0, width_, 100):  # 每隔100个像素绘制一个刻度
        cv2.line(img_, (x, 0), (x, 10), (0, 0, 255), 2)  # 绘制刻度线
        cv2.putText(img_, str(x), (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)  # 标注刻度值
    # 绘制Y轴
    cv2.line(img_, (0, 0), (0, height_ - 1), (0, 0, 255), 2)  # 绘制垂直直线
    for y in range(0, height_, 100):  # 每隔100个像素绘制一个刻度
        cv2.line(img_, (0, y), (10, y), (0, 0, 255), 2)  # 绘制刻度线
        cv2.putText(img_, str(y), (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)  # 标注刻度值

    return img_

def draw_time(_img):
    # 获取当前时间
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # 获取图像的高度和宽度
    height, width = _img.shape[:2]
    # 计算文本的位置，将其放置在图像的左上角
    text_position = (20, 30)  # 调整 20 和 30 以改变文本的位置
    # 绘制文本，颜色改为蓝色 (255, 0, 0)，字体大小调小为 0.7
    cv2.putText(_img, current_time, text_position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    return _img


#最后封装--视频和监控
def predict_and_detect(frame,track_info,lock,shared_results,deepsort,video_result=None,camera_id=None,array=None):

    #测试用例
    #array = [[300, 300], [750, 300], [1100, 700], [100, 700]]
    # roi相关代码
    roi_image = None
    height, width = frame.shape[:2]
    #如果有array  则绘制roi框
    if array is not None:
        points = np.array(array,np.int32)
        # 调整数组形状为OpenCV要求的格式：(N,1,2)
        points = points.reshape((-1, 1, 2))
        # 框框
        cv2.polylines(frame, [points], True, (0, 255, 255), thickness=2)
        # 创建一个与图像大小相同的黑色掩码
        mask = np.zeros_like(frame)
        # 在掩码上绘制多边形5
        cv2.fillPoly(mask, [points], (255, 255, 255))
        # 使用掩码提取感兴趣区域roi
        roi_image = cv2.bitwise_and(frame, mask)

    last_scene_check_time = time.time()  # # 初始化上次检测时间
    start_time = cv2.getTickCount()  # 帧率检测开始时间戳
    # 初始化字典用于存储每个 track 的信息

    #线程1：运行粗略YOLO
    t1 = threading.Thread(target=lambda: shared_results.update({"coarse_boxes": run_coarse_detection(frame, coarse_model,roi_image=roi_image)}))
    #线程2：运行精细YOLO
    t2 = threading.Thread(target=lambda: shared_results.update({"fine_boxes": run_fine_detection(frame, fine_model,roi_image=roi_image)}))

    # shared_results.update({"coarse_boxes": run_coarse_detection(frame, coarse_model,roi_image=roi_image)})

    #run_fine_detection.delay(frame, fine_model, roi_image=roi_image)
    # **场景检测：只在时间间隔超过 `scene_check_interval` 秒时运行**  按道理是要默认运行的
    current_time = time.time()
    #if current_time - last_scene_check_time >= scene_check_interval:
        #t3 = threading.Thread(target=scene_analysis, args=(frame,lock,shared_results))
        #t3.start()
        #last_scene_check_time = current_time  # 更新上次检测时间
        #t3.join()  # 等待场景分析完成

    #启动线程
    t1.start()
    t2.start()

    # 等待所有线程结束
    t1.join()
    t2.join()

    # 摄像头监控的目标可视化及数据写入
    if camera_id is not None:
        visualize_detections(frame, deepsort, track_info, shared_results,camera_id)

    #视频检测任务的可视化
    else:
        visualize_detections_video(frame, deepsort, track_info,shared_results,video_result)

    #绘制坐标轴
    #draw_axes(frame,height,width)


    end_time = cv2.getTickCount()
    total_time = (end_time - start_time) / cv2.getTickFrequency()
    avg_frame_per_second = 1 / total_time
    #print(f"⏱️  每帧时间: {total_time:.2f}s, FPS: {avg_frame_per_second:.2f}")
    start_time = end_time

    return frame

