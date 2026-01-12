#vehicle/tasks.py
import ast
import asyncio
import random
import smtplib
import string
from email.mime.text import MIMEText
from email.header import Header
import threading
import time
from array import array
from pathlib import Path
import base64
from typing import Dict
import schedule
import yaml
from channels.generic.websocket import AsyncWebsocketConsumer
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from .models import Camera, VehicleDetection, ResultData
from channels.layers import get_channel_layer
from asgiref.sync import async_to_sync

from .utils.redis_utils import redis_client
from .utils.yolo_utils import predict_and_detect, VehicleRecord, draw_time
from celery import shared_task
from .models import VideoTask
from django.utils import timezone
import cv2
import tempfile
from io import BytesIO
import logging
import os
from .utils.minio_utils import minio_client, minio_endpoint
logger = logging.getLogger(__name__)

#自动写入检测数据数据库时间,单位：分钟
WRITE_SPAN = 0.5

# **加载 YAML 配置**
def load_config(file_path="config.yaml"):
    with open(file_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


config = load_config()

def create_video_writer(video_cap, output_filename):
    # 获取输出文件的目录路径
    output_dir = os.path.dirname(output_filename)

    # 检查目录是否存在，如果不存在则创建
    if not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir)
            print(f"成功创建目录: {output_dir}")
        except OSError as e:
            print(f"创建目录时出错: {e}")
            return

    # grab the width, height, and fps of the frames in the video stream.
    frame_width = int(video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(video_cap.get(cv2.CAP_PROP_FPS))
    # initialize the FourCC and a video writer object
    fourcc = cv2.VideoWriter.fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_filename, fourcc, fps,
                             (frame_width, frame_height))
    return writer


@shared_task(bind=True, max_retries=3, default_retry_delay=30)
def process_video_task(self, task_id, bucket_name, video_name,results_name):
    #array = [[62, 135], [459, 517], [946, 526], [945, 189], [248, 72]]
    array = None
    # 线程共享变量（用于存储检测结果）
    deepsort = DeepSort(n_init=config["deepsort"]["n_init"])  # 跟踪器设置
    shared_results = {
        "coarse_boxes": [],
        "fine_boxes": [],
        "scene_status": "day",  # 预设白天  day  and night
        "traffic_status": "normal"  # 预设无拥堵  congested  and  normal
    }
    track_info = {}
    lock = threading.Lock()  # 线程锁，确保数据同步

    #视频检测结果字典
    video_result = {
        "total_vehicle_count": 0,
        "car_count": 0,
        "bus_count": 0,
        "van_count": 0,
        "truck_count": 0,
        "dangerous_vehicle_count": 0,
        "car_flow": 0,
        "average_speed": 0.0
    }

    try:
        # 获取视频任务实例
        video_task = VideoTask.objects.get(id=task_id)
        try:
            # 从MinIO下载视频
            response = minio_client.get_object(bucket_name, video_name)
            video_data = response.read()
        except Exception as e:
            print(f"（task）无法从MinIO下载视频: {str(e)}")
            raise

        # 使用临时文件处理视频
        file_ext = Path(video_name).suffix or '.mp4'
        with tempfile.NamedTemporaryFile(suffix=f'.{file_ext}') as tmp_video:
            tmp_video.write(video_data)
            tmp_video.flush()

            # 处理视频的示例：生成低分辨率版本
            cap = cv2.VideoCapture(tmp_video.name)
            if not cap.isOpened():
                raise Exception("（task）无法打开视频文件")

            # 获取视频参数
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            # 创建输出路径
            output_name = f"{bucket_name}/results/{video_name}"
            output_path = os.path.join(tempfile.gettempdir(), os.path.basename(output_name))

            # 创建视频写入器
            fourcc = cv2.VideoWriter.fourcc(*'avc1')
            out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

            # 处理每一帧
            print("(task)视频正在处理...")
            while True:
                success, img = cap.read()
                if not success:
                    print("（task）无法读取视频帧")
                    break
                result_img = predict_and_detect(img,track_info, lock,shared_results,deepsort,video_result=video_result,array=array)

                out.write(result_img)
                # cv2.imshow('result', result_img)
                # cv2.waitKey(1)
            cap.release()
            cv2.destroyAllWindows()
            out.release()

            # 上传处理后的视频到MinIO,路由与数据库记录的一致，这边不再作修改
            results_name = "results/"+results_name
            with open(output_path, 'rb') as f:
                processed_data = f.read()
                minio_client.put_object(
                    bucket_name,
                    results_name,
                    BytesIO(processed_data),
                    length=len(processed_data)
                )

            video_task.status = VideoTask.TaskStatus.SUCCESS
            video_task.completed_at = timezone.now()

            # 更新任务状态，写入检测结果
            video_task.total_vehicle_count = video_result["total_vehicle_count"]
            video_task.car_count = video_result["car_count"]
            video_task.bus_count = video_result["bus_count"]
            video_task.van_count = video_result["van_count"]
            video_task.truck_count = video_result["truck_count"]
            video_task.dangerous_vehicle_count = video_result["dangerous_vehicle_count"]
            video_task.car_flow = video_result["total_vehicle_count"]//video_task.video_time*60
            video_task.average_speed = video_result["average_speed"]//video_result["total_vehicle_count"]

            video_task.save()

        # 清理临时文件
        if os.path.exists(output_path):
            os.remove(output_path)

        print(f"(task)视频{task_id}处理完成")

    except VideoTask.DoesNotExist:
        print(f"（task）视频任务 {task_id} 不存在")
        raise
    except Exception as exc:
        print(f"（task）处理视频任务失败: {exc}")

# 使用 shared_task 装饰器定义一个 Celery 任务
# bind=True 表示任务函数的第一个参数是任务实例本身
# max_retries=3 表示任务失败时最多重试3次
# default_retry_delay=30 表示每次重试的默认延迟时间为30秒


# @shared_task(bind=True, max_retries=3, default_retry_delay=30)
# def monitor_start(self):
#     try:
#         # 从数据库获取所有的摄像头 Camera
#         cameras = Camera.objects.all()
#
#         for camera in cameras:
#             single_monitor_task.delay(url,camera.id)
#     except Exception as e:
#         self.retry(exc=e)



# 图片生产者
@shared_task(bind=True)
def single_monitor_task(self, url, camera_id):

    simple_model = YOLO("yolo11n.pt")
    # 线程共享变量（用于存储检测结果）
    deepsort = DeepSort(n_init=config["deepsort"]["n_init"])  # 跟踪器设置
    shared_results = {
        "coarse_boxes": [],
        "fine_boxes": [],
        "scene_status": "day",  # 预设白天  day  and night
        "traffic_status": "normal"  # 预设无拥堵  congested  and  normal
    }
    track_info = {}
    lock = threading.Lock()  # 线程锁，确保数据同步
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        raise Exception(f"Failed to open camera {url}")

    # 检查时间，检查摄像头状态、schedule 任务，单位：秒
    query_time = 5.0
    query_begin_time = time.time()
    camera = Camera.objects.get(id=camera_id)
    try:
        # 设置定时任务
        schedule.every(WRITE_SPAN).minutes.do(write_result_data, camera_id=camera_id)
        print(f"camera_{camera.id}监控任务已启动")
        if camera.status != Camera.CameraStatus.ONLINE:
            cap.release()
            print(f"摄像头 {url} 未打开")
        if camera.points:
            array = ast.literal_eval(camera.points)
        else:
            array = None
        while camera.status == Camera.CameraStatus.ONLINE:
            start_time = time.time()
            current_time = time.time()
            success, img = cap.read()
            if not success:
                print(f"Failed to read frame from camera {url}")
                break

            result_img = predict_and_detect(img, track_info, lock, shared_results, deepsort, camera_id=camera_id,array=array)
            #不检测
            #result_img = draw_time(img)
            #result_img = img

            #简单检测
            #result_img , _ = simple_predict_and_detect(simple_model,img)

            # 定期检查摄像头状态
            if current_time - query_begin_time > query_time:
                query_begin_time = time.time()
                # 执行定时任务
                schedule.run_pending()
                camera = Camera.objects.get(id=camera_id)
                if camera.status != Camera.CameraStatus.ONLINE:
                    cap.release()
                    print(f"摄像头已关闭Camera {url} is inactive")
                    break

            # 检查队列长度，若超过最大长度则等待
            queue_length = redis_client.llen(f'camera_{camera_id}')
            # 队列满时,等待消费
            if queue_length > 500:
                time.sleep(1)
            else:
                # 将视频帧存到 redis 队列
                # 编码为 JPEG，设置压缩质量为 50
                jpeg_quality = 50  # 可根据需要调整压缩质量
                _, buffer = cv2.imencode('.jpg', result_img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                # 将 JPEG 编码转换为 base64
                base64_image = base64.b64encode(buffer).decode('utf-8')
                # 将 base64 字符串存到 redis 队列
                redis_client.rpush(f'camera_{camera_id}', base64_image)

            end_time = time.time()
            print(f"帧处理时间: {end_time - start_time:.2f}秒")

        print(f"camera_{camera.id}celery 任务已结束")
        # 将摄像头状态设置为 OFFLINE
        camera.status = Camera.CameraStatus.OFFLINE
        camera.save()

    except Exception as e:
        print(f"tasks.py:检测任务出错: {e}")
        # 将摄像头状态设置为 OFFLINE
        camera.status = Camera.CameraStatus.OFFLINE
        camera.save()

    finally:
        cap.release()
        cv2.destroyAllWindows()
        key = f'camera_{camera_id}'
        # 在任务开始时删除对应的 Redis 键
        redis_client.delete(key)


#定时记录数据
def write_result_data(camera_id):
    warning_type = ""
    camera = Camera.objects.get(id=camera_id)
    now = timezone.now()
    span = now - timezone.timedelta(minutes=WRITE_SPAN)
    road_capacity = camera.road_capacity
    #获取最近的VehicleDetection数据
    recent_detections = VehicleDetection.objects.filter(
        camera_id=camera_id,
        vehicle_appearance_time__gte=span,
        vehicle_appearance_time__lte=now
    )
    # 初始化统计数据
    total_vehicle_count = 0
    car_count = 0
    bus_count = 0
    van_count = 0
    truck_count = 0
    dangerous_vehicle_count = 0
    average_speed = 0.0
    # 统计各类车辆数量
    for detection in recent_detections:
        total_vehicle_count += 1
        if detection.vehicle_type == 'car':
            car_count += 1
        elif detection.vehicle_type == 'bus':
            bus_count += 1
        elif detection.vehicle_type == 'van':
            van_count += 1
        elif detection.vehicle_type == 'truck':
            truck_count += 1
        else:
            dangerous_vehicle_count += 1
    #计算平均速度
    if total_vehicle_count > 0:
        average_speed = sum(detection.speed for detection in recent_detections) / total_vehicle_count
    #车流量，单位：辆/分钟
    car_flow = total_vehicle_count // WRITE_SPAN
    #道路拥堵系数
    TPI = total_vehicle_count / road_capacity
    #根据车辆总数判断拥堵情况
    if TPI > 0.8:
        warning_type = ResultData.WarningType.CHOKE
    elif car_flow > road_capacity // WRITE_SPAN * 0.5:
        warning_type = ResultData.WarningType.BIGFLOW
    elif truck_count>=1 or dangerous_vehicle_count>=1:
        warning_type = ResultData.WarningType.SPECIAL
    else:
        warning_type = ResultData.WarningType.NORMAL

    # 创建并保存 ResultData 实例
    ResultData.objects.create(
        camera=camera,
        total_vehicle_count=total_vehicle_count,
        car_count=car_count,
        bus_count=bus_count,
        van_count=van_count,
        truck_count=truck_count,
        dangerous_vehicle_count=dangerous_vehicle_count,
        car_flow=car_flow,
        TPI=TPI,
        time_span=WRITE_SPAN,
        warning_type=warning_type,
        average_speed=average_speed,
    )
    print(f"ResultData of camera {camera_id}已成功写入数据库")


def generate_verification_code(length=6):
    characters = string.ascii_letters + string.digits
    code = ''.join(random.choice(characters) for i in range(length))
    return code
@shared_task(bind=True, max_retries=3, default_retry_delay=30)
def send_email(self, receiver_email):
    code = generate_verification_code()
    # 发件人邮箱
    sender_email = '2847255494@qq.com'
    # 发件人邮箱授权码
    sender_password = 'xvxqmtwfunbgdgfe'
    # 邮件主题
    subject = '邮箱验证码'
    # 邮件内容
    content = f'您的邮箱验证码是：{code}，请在规定时间内完成验证。'
    sender_nickname = 'yj'

    # 创建邮件对象
    message = MIMEText(content, 'plain', 'utf-8')
    message['From'] = f"{Header(sender_nickname, 'utf-8')} <{sender_email}>"
    message['To'] = Header(receiver_email, 'utf-8')
    message['Subject'] = Header(subject, 'utf-8')

    try:
        # 连接SMTP服务器
        smtp_obj = smtplib.SMTP_SSL('smtp.qq.com', 465)
        # 登录发件人邮箱
        smtp_obj.login(sender_email, sender_password)
        # 发送邮件
        smtp_obj.sendmail(sender_email, receiver_email, message.as_string())
        print('邮件发送成功')
        # 将验证码存入redis，五分钟过期
        redis_client.setex(receiver_email, 300, code)

    except smtplib.SMTPException as e:
        print(f'邮件发送失败，错误信息：{e}')
    finally:
        # 关闭连接
        smtp_obj.quit()




@shared_task(bind=True, max_retries=3, default_retry_delay=30)
def process_image_task(self, image_path):
    pass

@shared_task(bind=True, max_retries=3, default_retry_delay=30)
def analyze_data(self,data):
    pass

def predict(chosen_model, img, classes=[], conf=0.5):
    if classes:
        results = chosen_model.predict(img, classes=classes, conf=conf)
    else:
        results = chosen_model.predict(img, conf=conf)

    return results

#简单模型检测测试
def simple_predict_and_detect(chosen_model, img, classes=[], conf=0.5, rectangle_thickness=2, text_thickness=1):
    results = predict(chosen_model, img, classes, conf=conf)
    for result in results:
        for box in result.boxes:
            cv2.rectangle(img, (int(box.xyxy[0][0]), int(box.xyxy[0][1])),
                          (int(box.xyxy[0][2]), int(box.xyxy[0][3])), (255, 0, 0), rectangle_thickness)
            cv2.putText(img, f"{result.names[int(box.cls[0])]}",
                        (int(box.xyxy[0][0]), int(box.xyxy[0][1]) - 10),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), text_thickness)
    return img, results