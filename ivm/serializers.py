from rest_framework import serializers
from django.contrib.auth.hashers import make_password
from .models import *

class UserSerializer(serializers.ModelSerializer):
    """
    用于序列化和反序列化 User 模型的序列化器。
    该序列化器会处理用户的密码加密，并定义了创建和更新用户的方法。
    # GET 请求列表对应 list 方法，用于获取资源列表
    # GET 请求单个资源对应 retrieve 方法，用于获取单个资源
    # POST 请求对应 create 方法，用于创建新资源
    # PUT 请求对应 update 方法，用于完整更新资源
    # PATCH 请求对应 partial_update 方法，用于部分更新资源
    # DELETE 请求对应 destroy 方法，用于删除资源
    """
    # 定义 password 字段为只写字段，且为必填项
    password = serializers.CharField(write_only=True, required=True)
    class Meta:
        """
        定义序列化器的元数据。
        """
        # 指定序列化器关联的模型为 User
        model = User
        # 指定要序列化的字段
        fields = ['id', 'username', 'first_name','last_name','date_joined','email', 'role', 'password']
    def create(self, validated_data):
        """
        创建一个新的 User 实例。
        在创建用户之前，将密码进行加密处理。

        :param validated_data: 经过验证的数据
        :return: 创建好的 User 实例
        """
        # 使用 Django 的 make_password 函数对密码进行加密
        validated_data['password'] = make_password(validated_data.pop('password'))
        # 调用父类的 create 方法创建用户实例
        return super().create(validated_data)


class CameraSerializer(serializers.ModelSerializer):
    # 定义 password 字段为只写字段
    #隐藏字段

    password = serializers.CharField(write_only=True)
    class Meta:
        model = Camera
        exclude = ['points']

class LoginSerializer(serializers.Serializer):
    username = serializers.CharField()
    password = serializers.CharField(write_only=True)

class ImageTaskSerializer(serializers.ModelSerializer):
    class Meta:
        model = ImageTask
        fields = '__all__'

class VideoTaskSerializer(serializers.ModelSerializer):
    class Meta:
        model = VideoTask
        fields = '__all__'

class LogSerializer(serializers.ModelSerializer):
    user = UserSerializer()
    class Meta:
        model = Log
        fields = '__all__'

class VehicleDetectionSerializer(serializers.ModelSerializer):
    camera = CameraSerializer()
    class Meta:
        model = VehicleDetection
        #排除轨迹
        fields = '__all__'

class VehicleWarningImageViewSerializer(serializers.ModelSerializer):
    #返回外键详细信息
    vehicle_detection = VehicleDetectionSerializer()
    class Meta:
        model = VehicleWarningImage
        fields = '__all__'

class ResultDataSerializer(serializers.ModelSerializer):
    class Meta:
        model = ResultData
        fields = '__all__'

class MonitorPlaybackSerializer(serializers.ModelSerializer):
    camera = CameraSerializer()
    class Meta:
        model = MonitorPlayback
        fields = '__all__'

class ReservationSerializer(serializers.ModelSerializer):
    class Meta:
        model = Reservation
        fields = '__all__'