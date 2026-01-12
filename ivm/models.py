from dataclasses import dataclass
from typing import NamedTuple, List, Optional

from django.db import models
from django.core.validators import MinValueValidator

# models.py
from django.contrib.auth.models import AbstractUser

class User(AbstractUser):
    class Role(models.TextChoices):
        ADMIN = 'ADMIN', 'Admin'
        OPERATOR = 'OPERATOR', 'Operator'
        USER = 'USER', 'User'

    #部门
    department = models.CharField(
        max_length=50,
        blank=True,  # 允许为空
        null=True,  # 允许为空
        verbose_name='部门'
    )
    role = models.CharField(
        max_length=10,
        choices=Role.choices,
        default=Role.USER,
        verbose_name='用户角色'
    )
    # 覆盖默认字段定义
    username = models.CharField(
        max_length=50,
        unique=True,
        verbose_name='用户名'
    )
    email = models.EmailField(
        '邮箱地址',
        blank=False,
        null=True,
    )
    phone = models.CharField(
        max_length=20,
        blank=True,  # 保持与AbstractUser默认行为一致
        null=True,
    )

    # 必须保留的元数据
    USERNAME_FIELD = 'username'
    REQUIRED_FIELDS = ['email']  # 使用createsuperuser时需要的字段
    class Meta:
        # 为该模型指定一个人类可读的单数名称，用于 Django 管理界面等地方，这里表示单个用户
        verbose_name = '用户'
        # 为该模型指定一个人类可读的复数名称，用于 Django 管理界面等地方，这里表示用户管理相关
        verbose_name_plural = '用户管理'

    def __str__(self):
        return self.username

class Log(models.Model):
    # 日志级别，使用选择字段来限制可选的值
    LOG_LEVELS = (
        ('DEBUG', 'Debug'),
        ('INFO', 'Info'),
        ('WARNING', 'Warning'),
        ('ERROR', 'Error'),
        ('CRITICAL', 'Critical'),
    )
    level = models.CharField(max_length=20, choices=LOG_LEVELS, default='INFO')
    # 日志的具体内容
    message = models.TextField()
    # 日志发生的时间，自动记录创建时间
    create_time = models.DateTimeField(auto_now_add=True)
    # 产生日志的模块或服务名称
    module = models.CharField(max_length=100, blank=True, null=True)
    # 关联的用户，如果有用户操作产生的日志
    user = models.ForeignKey(User, on_delete=models.SET_NULL, blank=True, null=True)

    def __str__(self):
        return f"{self.create_time} - {self.level} - {self.message[:50]}"

class Camera(models.Model):
    class CameraStatus(models.TextChoices):
        ONLINE = '在线'
        OFFLINE = '离线'
        FAULT = '故障'

    # 摄像头ID，自增主键
    id = models.AutoField(primary_key=True)
    # 摄像头所在区域信息，可为空
    area_info = models.TextField(blank=True, null=True)
    # 摄像头的IP地址
    ip_address = models.GenericIPAddressField()
    #用户名
    username = models.CharField(max_length=50,null=True)
    #密码
    password = models.CharField(max_length=50,null=True)
    # 摄像头的位置信息，可为空
    location_info = models.TextField(blank=True, null=True)
    # 摄像头的描述信息，可为空
    description = models.TextField(blank=True, null=True)
    # 摄像头的状态，可选值为ONLINE、OFFLINE、FAULT，默认为OFFLINE
    status = models.CharField(
        max_length=10,
        choices=CameraStatus.choices,
        default=CameraStatus.OFFLINE
    )
    # 经纬度坐标（格式示例：22.5484,114.0645）
    latitude = models.CharField(
        max_length=25,
        blank=True,
        null=True,
        verbose_name='纬度'
    )
    longitude = models.CharField(
        max_length=25,
        blank=True,
        null=True,
        verbose_name='经度'
    )
    # 封面图片url
    cover_url = models.CharField(max_length=255, blank=True, null=True)
    # 摄像头创建时间，自动记录创建时的时间
    create_time = models.DateTimeField(auto_now_add=True)

    #WebSocket路径
    web_socket_path = models.CharField(max_length=255, blank=True, null=True)

    #感兴趣区域标定点
    points = models.CharField(max_length=2550, blank=True, null=True)

    #路段限速单位km/h
    speed_limit = models.IntegerField(default=50, null=True, blank=True)

    #道路最大容量（不拥堵情况）
    road_capacity = models.IntegerField(default=100, null=True, blank=True)

    #禁止通行类型
    prohibited_vehicle_types = models.CharField(max_length=255, blank=True, null=True)

    def __str__(self):
        return f"Camera {self.id} at {self.location_info}"

#管控车辆轨迹记录
class VehicleTrack(models.Model):
    # 车辆轨迹记录ID，自增主键
    id = models.BigAutoField(primary_key=True)
    # 捕获到的摄像头
    camera = models.ForeignKey(Camera, on_delete=models.CASCADE)
    # 车牌号
    car_number = models.CharField(max_length=20, blank=True, null=True)
    # 车辆类型
    vehicle_type = models.CharField(max_length=20, blank=True, null=True)
    # 地点描述
    location = models.TextField(blank=True, null=True)


class VehicleDetection(models.Model):
    # 车辆检测记录ID，自增主键
    id = models.BigAutoField(primary_key=True)
    # 车辆出现的时间戳
    vehicle_appearance_time = models.DateTimeField(blank=True, null=True)
    # 车辆消失的时间戳
    vehicle_disappearance_time = models.DateTimeField(blank=True, null=True)
    # 关联的摄像头，当摄像头删除时，该车辆检测记录也会被删除
    camera = models.ForeignKey(Camera, on_delete=models.CASCADE)
    # 车辆的唯一标识符
    vehicle_id = models.IntegerField(blank=True, null=True)
    # 车辆类型，最大长度20，可为空
    vehicle_type = models.CharField(max_length=20, blank=True, null=True)
    # 车辆的轨迹信息，以JSON格式存储
    # vehicle_trajectory = models.JSONField()
    # 检测的置信度，可为空
    confidence = models.FloatField(blank=True, null=True)
    # 车辆的速度，可为空
    speed = models.FloatField(blank=True, null=True)
    # 车辆是否异常，默认为False
    abnormal_status = models.BooleanField(default=False)

    class Meta:
        indexes = [
            models.Index(fields=['vehicle_appearance_time']),
        ]

    def __str__(self):
        return f"Detection {self.id} at {self.vehicle_appearance_time}"


#上传的视频的处理结果,视频检测比较久要使用celery后台检测
class VideoTask(models.Model):
    class TaskStatus(models.TextChoices):
        SUCCESS = 'SUCCESS','成功'
        PROCESSING = 'PROCESSING','处理中'
        FAIL = 'FAIL' , '失败'

    id = models.AutoField(primary_key=True)
    #创建者
    creator = models.ForeignKey(User, on_delete=models.CASCADE,default=1)
    # 检测任务开始时间，可为空
    started_at = models.DateTimeField(blank=True, null=True)
    # 检测任务完成时间，可为空
    completed_at = models.DateTimeField(blank=True, null=True)
    #处理状态
    status = models.CharField(
        max_length=10,
        choices=TaskStatus.choices,
        default=TaskStatus.PROCESSING
    )
    # 保存的minio路径
    original_path = models.CharField(max_length=255,blank=True, null=True)
    # 检测结果的minio路径
    result_path = models.CharField(max_length=255,blank=True, null=True)
    #视频时长单位秒
    video_time = models.IntegerField(blank=True,null=True)
    #视频大小单位MB
    video_size = models.CharField(max_length=255,blank=True,null=True)
    # 检测失败时的错误信息，可为空
    error_message = models.TextField(max_length=255,blank=True, null=True)
    # 封面图片url
    cover_url = models.CharField(max_length=255,blank=True, null=True)
    # 感兴趣区域标定点
    points = models.CharField(max_length=2550, blank=True, null=True)

    #视频检测结果
    # 图像中检测到的车辆总数，使用MinValueValidator确保数量不小于0
    total_vehicle_count = models.IntegerField(verbose_name="车辆总数", blank=True, null=True,default=0)
    # 图像中检测到的轿车数量，使用MinValueValidator确保数量不小于0
    car_count = models.IntegerField(verbose_name="轿车数量", blank=True, null=True,default=0)
    # 图像中检测到的巴士数量，使用MinValueValidator确保数量不小于0
    bus_count = models.IntegerField(verbose_name="巴士数量", blank=True, null=True,default=0)
    # 图像中检测到的面包车数量，使用MinValueValidator确保数量不小于0
    van_count = models.IntegerField(verbose_name="面包车数量", blank=True, null=True,default=0)
    # 图像中检测到的卡车数量，使用MinValueValidator确保数量不小于0
    truck_count = models.IntegerField(verbose_name="卡车数量", blank=True, null=True,default=0)
    # 图像中检测到的危险车辆数量，使用MinValueValidator确保数量不小于0
    dangerous_vehicle_count = models.IntegerField(verbose_name="危险车辆数量", blank=True, null=True,default=0)
    # 车流量  辆/分钟
    car_flow = models.IntegerField(verbose_name="车流量", blank=True, null=True,default=0)
    # 车辆平均速度
    average_speed = models.FloatField(verbose_name="车辆平均速度", blank=True, null=True,default=0)


#上传的图片的处理结果，图片检测比较快直接返回
class ImageTask(models.Model):
    id = models.AutoField(primary_key=True)
    #创建者
    creator = models.ForeignKey(User, on_delete=models.CASCADE,default=1)
    # 检测任务完成时间，可为空
    completed_at = models.DateTimeField(auto_now_add=True)
    # 保存的minio路径
    original_path = models.CharField(max_length=255,blank=True, null=True)
    # 检测结果的minio路径
    result_path = models.CharField(max_length=255,blank=True, null=True)
    # 图盘大小单位MB
    image_size = models.CharField(max_length=255,blank=True, null=True)

#定时写入道路状况数据
class ResultData(models.Model):
    # 统计结果ID，自增主键
    id = models.AutoField(primary_key=True, verbose_name="异常图片ID")

    #道路状况类型
    class WarningType(models.TextChoices):
        BIGFLOW = '车流量大'
        CHOKE = '道路拥堵'
        ACCIDENT = '道路事故'
        SPECIAL = '特殊车辆'
        NORMAL = '正常'

    # 检测到的摄像头
    camera = models.ForeignKey(Camera, on_delete=models.CASCADE)
    # 图像中检测到的车辆总数，使用MinValueValidator确保数量不小于0
    total_vehicle_count = models.IntegerField(verbose_name="车辆总数",blank=True, null=True)
    # 图像中检测到的轿车数量，使用MinValueValidator确保数量不小于0
    car_count = models.IntegerField(verbose_name="轿车数量",blank=True, null=True)
    # 图像中检测到的巴士数量，使用MinValueValidator确保数量不小于0
    bus_count = models.IntegerField(verbose_name="巴士数量",blank=True, null=True)
    # 图像中检测到的面包车数量，使用MinValueValidator确保数量不小于0
    van_count = models.IntegerField(verbose_name="面包车数量",blank=True, null=True)
    # 图像中检测到的卡车数量，使用MinValueValidator确保数量不小于0
    truck_count = models.IntegerField(verbose_name="卡车数量",blank=True, null=True)
    # 图像中检测到的危险车辆数量，使用MinValueValidator确保数量不小于0
    dangerous_vehicle_count = models.IntegerField(verbose_name="危险车辆数量",blank=True, null=True)
    #车流量  辆/秒
    car_flow = models.IntegerField(verbose_name="车流量",blank=True, null=True)
    #拥堵指数
    TPI = models.FloatField(verbose_name="拥堵指数",blank=True, null=True)
    warning_type = models.CharField(default=WarningType.NORMAL,max_length=100,blank=True, null=True)
    #车辆平均速度
    average_speed = models.FloatField(verbose_name="车辆平均速度",blank=True, null=True)
    #检测到的时间
    create_time = models.DateTimeField(auto_now_add=True)
    #记录的时间范围,单位：分钟
    time_span = models.IntegerField(verbose_name="时间范围",blank=True, null=True)

    def __str__(self):
        # 返回统计结果的字符串表示，包含关联任务和车辆总数
        return f"Stats for {self.camera} - Total: {self.total_vehicle_count}"

#单一车辆报警
class VehicleWarningImage(models.Model):
    id = models.AutoField(primary_key=True)
    #报警类型
    class WarningType(models.TextChoices):
        Car_Stop = '车辆违停'
        Car_OverSpeed = '车辆超速'
        #特殊车辆
        Car_Special = '特殊车辆'
    is_read = models.BooleanField(default=False)
    #报警的车辆信息
    warning_type = models.CharField(max_length=20,choices=WarningType.choices,blank=True, null=True)
    vehicle_detection = models.ForeignKey(VehicleDetection, on_delete=models.CASCADE)
    #报警截图
    image_url = models.CharField(max_length=255,blank=True, null=True)
    create_time = models.DateTimeField(auto_now_add=True)

#监控回放
class MonitorPlayback(models.Model):
    id = models.AutoField(primary_key=True)
    #监控的摄像头
    camera = models.ForeignKey(Camera, on_delete=models.CASCADE)
    #开始时间
    start_time = models.DateTimeField(blank=True, null=True)
    #结束时间
    end_time = models.DateTimeField(blank=True, null=True)
    #视频地址
    video_url = models.CharField(max_length=255,blank=True, null=True)
    #视频大小MB
    video_size = models.CharField(max_length=255,blank=True, null=True)
    #视频时长hh:mm:ss
    video_time = models.IntegerField(blank=True,null=True)
    # 封面图片url
    cover_url = models.CharField(max_length=255, blank=True, null=True)


class DriverUser(models.Model):
    id = models.AutoField(primary_key=True)
    #姓名
    name = models.CharField(max_length=255,blank=True, null=True)
    #手机号
    phone = models.CharField(max_length=255,blank=True, null=True)
    #车牌号
    car_number = models.CharField(max_length=255,blank=True, null=True)



#预约表单
class Reservation(models.Model):
    id = models.AutoField(primary_key=True)
    #预约人
    Driver = models.ForeignKey(DriverUser,on_delete=models.SET_NULL, blank=True, null=True, verbose_name='预约司机')
    name = models.CharField(max_length=255,blank=True, null=True)
    phone = models.CharField(max_length=255,blank=True, null=True)
    #车牌号
    car_number = models.CharField(max_length=255,blank=True, null=True)
    #车辆类型
    car_type = models.CharField(max_length=255,blank=True, null=True)
    #预约进入时间
    enter_time = models.DateTimeField(blank=True, null=True)
    #预约离开时间
    leave_time = models.DateTimeField(blank=True, null=True)
    #预约入口
    enter_point = models.CharField(max_length=255,blank=True, null=True)
    #预约出口
    leave_point = models.CharField(max_length=255,blank=True, null=True)
    # 添加处理时间和处理人
    processed_time = models.DateTimeField(blank=True, null=True, verbose_name='处理时间')
    processed_by = models.ForeignKey(User, on_delete=models.SET_NULL, blank=True, null=True, verbose_name='处理人员')
    #危险品信息（仅危险品车）
    dangerous_goods = models.CharField(max_length=255,blank=True, null=True)
    #危险品运输证url
    dangerous_certificate_url = models.CharField(max_length=255,blank=True, null=True)
    #运输任务说明
    description = models.CharField(max_length=255,blank=True, null=True)
    #相关证件url
    certificate_url = models.CharField(max_length=255,blank=True, null=True)
    #行驶路线
    driving_route = models.CharField(max_length=255,blank=True, null=True)
    #预约状态
    class ReservationStatus(models.TextChoices):
        PENDING = '待审核'
        APPROVED = '已通过'
        REJECTED = '已拒绝'
        CANCELED = '已取消'
    reservation_status = models.CharField(max_length=20,choices=ReservationStatus.choices,default=ReservationStatus.PENDING)
    #反馈信息
    feedback = models.CharField(max_length=255,blank=True, null=True)
    #创建时间
    create_time = models.DateTimeField(auto_now_add=True)