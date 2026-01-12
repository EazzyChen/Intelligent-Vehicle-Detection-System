
import tempfile
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from io import BytesIO
import numpy as np
from rest_framework import viewsets, permissions, status
from rest_framework.decorators import action, api_view
from rest_framework.views import APIView
from rest_framework.response import Response
from django.contrib.auth.hashers import check_password
from .serializers import UserSerializer, LoginSerializer, CameraSerializer, ImageTaskSerializer, VideoTaskSerializer, \
    LogSerializer, VehicleWarningImageViewSerializer, ResultDataSerializer, VehicleDetectionSerializer, \
    MonitorPlaybackSerializer, ReservationSerializer
from rest_framework.authtoken.models import Token

from .utils.log_utils import log_event
from .utils.page_utils import LogPagination, ResultDataPagination, VehicleDetectionPagination, WarningImagePagination, \
    MonitorPlaybackPagination
from .utils.redis_utils import redis_client
from .tasks import send_email
from .utils.permissions import IsAdmin,IsOperator
from .models import User, Camera, ImageTask, VideoTask, Log, VehicleWarningImage, ResultData, VehicleDetection, \
    MonitorPlayback, Reservation,  DriverUser
from .utils.minio_utils import minio_client,minio_endpoint
import cv2
from django.utils import timezone
from .tasks import process_video_task,single_monitor_task
from .utils.camera_utils import WS_HOST,RTSP_CHANNEL,RTSP_PORT
from .utils.yolo_image_utils import predict_and_detect_image

class TestView(APIView):
    # permission_classes = [permissions.IsAuthenticated]
    def get(self, request):
        return Response({'message': 'This is a test APIview'})

"""
使用viewSet 简化代码
ModelViewSet已经包含了默认的符合Restful规范的增删改查代码，序列化和反序列化的代码也已经封装好了
viewsets常用：
ModelViewSet：提供了默认的增删改查操作，适用于简单的模型管理场景。
ReadOnlyModelViewSet：提供了只读的操作，适用于展示数据的场景。
GenericViewSet：提供了通用的视图操作such as
   the `get_object` and `get_queryset` methods.
ViewSet:适用于自定义视图逻辑。
"""

class UserManageViewSet(viewsets.ModelViewSet):
    # 权限判断代码
    # AllowAny：允许所有用户访问视图
    # IsAuthenticated：只允许已认证的用户访问视图
    # IsAdminUser：只允许管理员用户访问视图
    # IsAuthenticatedOrReadOnly：允许已认证的用户访问视图，但只允许只读操作
    permission_classes = [IsAdmin]
    #queryset = User.objects.all()
    def get_queryset(self):
        # 按 id 倒序排列
        return User.objects.order_by('-id')
    serializer_class = UserSerializer

    def create(self, request, *args, **kwargs):
        try:
            serializer = self.get_serializer(data=request.data)
            serializer.is_valid(raise_exception=True)
            self.perform_create(serializer)
            headers = self.get_success_headers(serializer.data)

            # 手动生成 Token
            user = serializer.instance
            token, created = Token.objects.get_or_create(user=user)
            response_data = serializer.data
            response_data['token'] = token.key

            # 记录成功创建用户的日志
            log_message = f"Admin {request.user.username} created a new user {user.username}"
            log_event('INFO', log_message, 'UserManageViewSet', user=request.user)

            return Response(response_data, status=status.HTTP_201_CREATED, headers=headers)
        except Exception as e:
            # 记录创建用户失败的日志
            log_message = f"Failed to create a new user. Error: {str(e)}"
            log_event('ERROR', log_message, 'UserManageViewSet', user=request.user)
            return Response({'error': 'Failed to create a new user'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    # 自定义路径
    @action(detail=True, methods=['post'], url_path='changePassword')
    def change_password(self, request, pk=None):
        try:
            # 通过 pk 获取对象
            user = self.get_object()
            password = request.data.get('password')
            if password:
                user.set_password(password)
                user.save()

                # 记录密码修改成功的日志
                log_message = f"Admin {request.user.username} changed the password of user {user.username}"
                log_event('INFO', log_message, 'UserManageViewSet', user=request.user)

                return Response({'message': 'Password changed successfully'}, status=status.HTTP_200_OK)
            else:
                # 记录密码修改失败（缺少新密码）的日志
                log_message = f"Failed to change the password of user {user.username}. New password is required."
                log_event('WARNING', log_message, 'UserManageViewSet', user=request.user)
                return Response({'error': 'New password is required'}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as e:
            # 记录密码修改失败（其他错误）的日志
            log_message = f"Failed to change the password of user Error: {str(e)}"
            log_event('ERROR', log_message, 'UserManageViewSet', user=request.user)
            return Response({'error': 'Failed to change the password'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
class MeViewSet(viewsets.ModelViewSet):
    permission_classes = [permissions.IsAuthenticated]
    serializer_class = UserSerializer

    def list(self, request, *args, **kwargs):
        serializer = self.get_serializer(request.user)
        return Response(serializer.data)

    @action(methods=['post'], url_path='changePassword', detail=False)
    def change_password(self, request):
        user = request.user
        old_password = request.data.get('old_password')
        new_password = request.data.get('new_password')

        try:
            if not all([old_password, new_password]):
                # 记录缺少旧密码或新密码的日志
                log_message = f"User {user.username} failed to change password. Missing old password or new password."
                log_event('WARNING', log_message, 'MeViewSet', user=user)
                return Response({'message': '请输入原来的密码'}, status=status.HTTP_400_BAD_REQUEST)

            if check_password(old_password, user.password):
                user.set_password(new_password)
                user.save()
                # 记录密码修改成功的日志
                log_message = f"User {user.username} successfully changed the password."
                log_event('INFO', log_message, 'MeViewSet', user=user)
                return Response({'message': '密码修改成功'}, status=status.HTTP_200_OK)
            else:
                # 记录旧密码错误的日志
                log_message = f"User {user.username} failed to change password. Old password is incorrect."
                log_event('WARNING', log_message, 'MeViewSet', user=user)
                return Response({'message': '原来的密码错误请重新输入'}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as e:
            # 记录密码修改过程中出现异常的日志
            log_message = f"An error occurred while user {user.username} was changing password. Error: {str(e)}"
            log_event('ERROR', log_message, 'MeViewSet', user=user)
            return Response({'message': '密码修改过程中出现错误'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
"""
APIView相较于Django传统View的主要新增功能：
1. 支持多种请求方法映射
APIView 已经封装好了请求方法的映射，你只需要在视图类中定义 get、post、put、patch、delete 等方法，
DRF 会自动根据请求的 HTTP 方法调用相应的处理方法，简化了代码编写。
2. 自动解析请求数据
APIView 会根据请求的 Content-Type 自动解析请求数据，将其转换为 Python 数据类型（如字典、列表等），方便后续处理。
对于 JSON 格式的请求数据，会自动解析为 Python 字典。
3. 支持序列化和反序列化
View 本身不提供序列化和反序列化的功能，如果需要将数据库中的数据转换为 JSON 等格式返回给客户端，
或者将客户端发送的数据保存到数据库中，需要手动编写转换代码。
APIView 通常与 DRF 的序列化器（Serializer）结合使用，
序列化器可以方便地将模型实例转换为 JSON 等格式的数据（序列化），也可以将客户端发送的数据转换为模型实例（反序列化），并进行数据验证。
4. 支持多种响应格式
View：在 View 中，返回的响应通常是 HttpResponse 对象，需要手动设置响应的 Content-Type 等信息，
并且要将数据转换为相应的格式（如 JSON 字符串）。
APIView：APIView 支持多种响应格式，默认情况下会根据客户端的 Accept 头信息返回合适的响应格式，如 JSON、XML 等。可以通过 Response 对象来返回响应，DRF 会自动处理响应的格式和状态码。
**在 Django REST framework 里，request.data 可以处理多种格式的请求数据，像 JSON、表单数据等。只要请求数据中包含需要的字段，就可以通过 get 方法获取其值。
5. 提供认证和权限机制
View：View 本身没有内置的认证和权限机制，如果需要对视图进行认证和权限控制，需要手动编写代码来实现。
APIView：APIView 提供了丰富的认证和权限机制，可以通过设置 authentication_classes 和 permission_classes 
属性来指定使用的认证类和权限类，方便对视图进行访问控制。
"""

class LoginView(APIView):
    permission_classes = [permissions.AllowAny]

    def post(self, request):
        # 记录客户端 IP 地址
        client_ip = self.get_client_ip(request)
        # 反序列化
        serializer = LoginSerializer(data=request.data)
        # 反序列化校验
        if serializer.is_valid():
            username = serializer.validated_data['username']
            if not username:
                return Response({'message': '用户名或邮箱不能为空'}, status=status.HTTP_400_BAD_REQUEST)
            password = serializer.validated_data['password']
            if not password:
                return Response({'message': '密码不能为空'}, status=status.HTTP_400_BAD_REQUEST)
            try:
                #判断username是否为邮箱格式
                if '@' in username:
                    user = User.objects.get(email=username)
                else:
                    user = User.objects.get(username=username)

            except User.DoesNotExist:
                # 记录用户不存在的登录失败日志
                log_message = f"Login failed from IP {client_ip}. User {username} does not exist."
                log_event('WARNING', log_message, 'LoginView')
                return Response({'message': '用户不存在'}, status=status.HTTP_401_UNAUTHORIZED)

            if check_password(password, user.password):
                token, _ = Token.objects.get_or_create(user=user)
                # 记录登录成功的日志
                log_message = f"User {username} logged in successfully from IP {client_ip}."
                log_event('INFO', log_message, 'LoginView', user=user)

                return Response({
                    'token': token.key,
                    'user_id': user.id,
                    'username': user.username,
                    'role': user.role,
                })

            # 记录密码错误的登录失败日志
            log_message = f"Login failed from IP {client_ip}. User {username} entered incorrect password."
            log_event('WARNING', log_message, 'LoginView', user=user)
            return Response({'message': '密码错误'}, status=status.HTTP_401_UNAUTHORIZED)
        # 记录序列化校验失败的日志
        log_message = f"Login request from IP {client_ip} failed due to serializer validation errors: {serializer.errors}"
        log_event('WARNING', log_message, 'LoginView')
        return Response({'message': '序列化出错'}, status=status.HTTP_400_BAD_REQUEST)

    def get_client_ip(self, request):
        x_forwarded_for = request.META.get('HTTP_X_FORWARDED_FOR')
        if x_forwarded_for:
            ip = x_forwarded_for.split(',')[0]
        else:
            ip = request.META.get('REMOTE_ADDR')
        return ip

#邮箱验证码模块
#发送邮箱验证码
class SendEmailCodeView(APIView):
    def post(self, request):
        email_address = request.data.get('email_address')
        send_email.delay(email_address)
        return Response({'message': 'Email code sent successfully'}, status=status.HTTP_200_OK)
#校验邮箱验证码

#邮箱登录
class LoginByEmailView(APIView):
    permission_classes = [permissions.AllowAny]
    def post(self, request):
        email_address = request.data.get('email_address')
        email_code = request.data.get('email_code')
        if not email_address or not email_code:
            return Response({'message': 'Email address and email code are required'}, status=status.HTTP_400_BAD_REQUEST)
        redis_email_code = redis_client.get(email_address)
        if redis_email_code is None:
            return Response({'message': '验证码过期'}, status=status.HTTP_400_BAD_REQUEST)
        elif redis_email_code.decode() == email_code:
            try:
                user = User.objects.get(email=email_address)
                token, _ = Token.objects.get_or_create(user=user)
                return Response({
                    'token': token.key,
                    'user_id': user.id,
                    'username': user.username,
                    'role': user.role,
                })

            except User.DoesNotExist:
                return Response({'message': '用户不存在'}, status=status.HTTP_401_UNAUTHORIZED)


class ChangeEmailByCodeView(APIView):
    permission_classes = [permissions.IsAuthenticated]

    def post(self, request):
        module = 'ChangeEmailByCodeView'
        user = request.user
        email_address = request.data.get('email_address')
        email_code = request.data.get('email_code')

        # 记录开始处理修改邮箱请求的日志
        log_message = f"Processing email change request for user {user.username} with email {email_address}."
        log_event('INFO', log_message, module, user=user)

        if not email_address or not email_code:
            # 记录请求数据缺失的警告日志
            log_message = f"Email change request for user {user.username} with email {email_address} failed. Missing email address or email code."
            log_event('WARNING', log_message, module, user=user)
            return Response({'message': 'Email address and email code are required'}, status=status.HTTP_400_BAD_REQUEST)

        if redis_client.exists(email_address):
            # 记录开始从 Redis 获取验证码的日志
            log_message = f"Fetching email code for user {user.username} with email {email_address} from Redis."
            log_event('INFO', log_message, module, user=user)
            # 从 Redis 中获取验证码
            redis_email_code = redis_client.get(email_address)
            if redis_email_code is None:
                # 记录验证码过期的日志
                log_message = f"Email code for user {user.username} with email {email_address} has expired."
                log_event('WARNING', log_message, module, user=user)
                return Response({'message': '验证码过期'}, status=status.HTTP_400_BAD_REQUEST)
            elif redis_email_code.decode() == email_code:
                # 记录验证码验证通过的日志
                log_message = f"Email code verification successful for user {user.username} with email {email_address}."
                log_event('INFO', log_message, module, user=user)
                user.email = email_address
                user.save()
                # 记录邮箱修改成功的日志
                log_message = f"Email change successful for user {user.username} with email {email_address}."
                log_event('INFO', log_message, module, user=user)
                return Response({'message': '邮箱修改成功'}, status=status.HTTP_200_OK)
            else:
                # 记录验证码错误的日志
                log_message = f"Email code verification failed for user {user.username} with email {email_address}. Incorrect email code."
                log_event('WARNING', log_message, module, user=user)
                return Response({'message': '验证码错误'}, status=status.HTTP_400_BAD_REQUEST)
        else:
            # 记录验证码过期的日志
            log_message = f"Email code for user {user.username} with email {email_address} has expired."
            log_event('WARNING', log_message, module, user=user)
            return Response({'message': '验证码过期'}, status=status.HTTP_400_BAD_REQUEST)

#------------摄像头模块--------------
class CameraViewSet(viewsets.ModelViewSet):
    serializer_class = CameraSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        # 获取所有 Camera 对象
        queryset = Camera.objects.all().order_by('id')
        return queryset

    def get_permissions(self):
        if self.action in ['list']:
            return [permissions.IsAuthenticated()]
        else:
            return [IsOperator()]

    def create(self, request, *args, **kwargs):
        module = 'CameraCreateView'  # 假设这个方法在 CameraCreateView 视图中
        user = request.user
        log_event('INFO', f"Processing camera creation request for user {user.username}.", module, user=user)

        # 自动搞个封面
        # 地址：minio_endpoint/ivm/camera/cover_{id}
        # 启动 celery 任务
        # 反序列化
        serializer = self.get_serializer(data=request.data)
        if not serializer.is_valid():
            log_event('WARNING', f"Camera creation request for user {user.username} failed due to serializer validation errors: {serializer.errors}", module, user=user)
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        camera = serializer.save()
        camera_id = camera.id
        username = camera.username
        password = camera.password
        ip_address = camera.ip_address
        port = RTSP_PORT
        channel = RTSP_CHANNEL
        # 网络摄像头环境下，构建 RTSP 地址
        #rtsp_url = f"rtsp://{username}:{password}@{ip_address}:{port}/Streaming/Channels/{channel}"
        rtsp_url = f"{username}_{password}_{ip_address}.mp4"
        # 本地摄像头测试
        #rtsp_url = 0
        #视频模拟测试,创建摄像头时：
        #username = 606
        #password = 123
        #ip_address = 192.168.1.1
        #rtsp_url = "rtsp://606:123@192.168.1.1:554/Streaming/Channels/1.mp4"
        log_event('INFO', f"Camera creation request for user {user.username} processed successfully.", module, user=user)
        # 打开视频流
        cap = cv2.VideoCapture(rtsp_url)
        cover_url = None
        if cap.isOpened():
            # 获取一帧图像作为封面
            ret, frame = cap.read()
            _, img_encoded = cv2.imencode('.jpg', frame)
            img_bytes = img_encoded.tobytes()
            # 将字节流上传到 minio
            try:
                minio_client.put_object(
                    bucket_name='ivm',
                    object_name=f"camera/cover_{camera.id}.jpg",
                    data=BytesIO(img_bytes),
                    length=len(img_bytes),
                )
                cover_url = f"http://{minio_endpoint}/ivm/camera/cover_{camera.id}.jpg"
                log_event('INFO', f"Cover image uploaded successfully for camera {camera.id}.", module, user=user)
            except Exception as e:
                log_event('ERROR', f"Failed to upload cover image for camera {camera.id}. Error: {str(e)}", module, user=user)
        else:
            log_event('WARNING', f"Failed to open video stream for camera {camera.id}.", module, user=user)


        camera.status = Camera.CameraStatus.OFFLINE
        camera.web_socket_path = f"ws://{WS_HOST}/ws/ivm/{camera.id}/"
        camera.cover_url = cover_url
        camera.save()
        #celery,创建摄像头不启动，需要手动打开
        # single_monitor_task.delay(rtsp_url, camera_id)
        log_event('INFO', f"Camera {camera.id} created successfully.", module, user=user)

        return Response(serializer.data, status=status.HTTP_201_CREATED)

    def destroy(self, request, *args, **kwargs):
        module = 'CameraDestroyView'  # 假设该视图名为 CameraDestroyView
        user = request.user if hasattr(request, 'user') else None

        log_event('INFO', f"Processing camera deletion request for user {user.username}.", module, user=user)

        try:
            camera = self.get_object()
            if camera.status == 'ONLINE':
                log_event('WARNING', f"Camera deletion request for user {user.username} failed. Camera {camera.id} is currently online.", module, user=user)
                return Response({'message': '摄像头正在运行，无法删除'}, status=status.HTTP_400_BAD_REQUEST)
        except Camera.DoesNotExist:
            # 记录摄像头不存在的日志
            log_event('WARNING', f"Camera deletion request for user {user.username} failed. The camera does not exist.", module, user=user)
            return Response({'message': '摄像头不存在'}, status=status.HTTP_404_NOT_FOUND)

        log_event('INFO', f"Camera deletion request for user {user.username} processed successfully.", module, user=user)

        result = super().destroy(request, *args, **kwargs)

        log_event('INFO', f"Camera {camera.id} deleted successfully.", module, user=user)
        return result

    @action(methods=['post'], detail=True)
    def open(self, request, pk=None):
        module = 'CameraOpenView'
        user = request.user if hasattr(request, 'user') else None

        log_event('INFO', f"Processing camera opening request for user {user.username}.", module, user=user)

        try:
            camera = self.get_object()
            camera_id = camera.id
            if camera.status == Camera.CameraStatus.ONLINE:
                return Response({'message': '摄像头已经打开，无法打开'}, status=status.HTTP_400_BAD_REQUEST)

            # 启动 celery
            username = camera.username
            password = camera.password
            ip_address = camera.ip_address
            port = RTSP_PORT
            channel = RTSP_CHANNEL
            # 网络摄像头环境下，构建 RTSP 地址
            rtsp_url = f"rtsp://{username}:{password}@{ip_address}:{port}/Streaming/Channels/{channel}"
            # --本地摄像头测试--
            rtsp_url = f"{username}_{password}_{ip_address}.mp4"

            log_event('INFO', f"Camera opening request for user {user.username} processed successfully.", module, user=user)

            single_monitor_task.delay(rtsp_url, camera_id)
            camera.status = Camera.CameraStatus.ONLINE
            camera.save()

            log_event('INFO', f"Camera {camera.id} opened successfully.", module, user=user)

            return Response({'message': '摄像头打开成功'}, status=status.HTTP_200_OK)
        except Camera.DoesNotExist:
            log_event('WARNING', f"Camera opening request for user {user.username} failed. The camera does not exist.", module, user=user)
            return Response({'message': '摄像头不存在'}, status=status.HTTP_404_NOT_FOUND)

    @action(methods=['post'], detail=True)
    def close(self, request, pk=None):
        module = 'CameraCloseView'
        user = request.user if hasattr(request, 'user') else None

        log_event('INFO', f"Processing camera closing request for user {user.username}.", module, user=user)

        try:
            camera = self.get_object()
            if camera.status == Camera.CameraStatus.OFFLINE:
                log_event('WARNING', f"Camera closing request for user {user.username} failed. Camera {camera.id} is already offline.", module, user=user)
                return Response({'message': '摄像头已经关闭，无法关闭'}, status=status.HTTP_400_BAD_REQUEST)

            camera.status = Camera.CameraStatus.OFFLINE
            camera.save()

            log_event('INFO', f"Camera {camera.id} closed successfully.", module, user=user)

            return Response({'message': '摄像头关闭成功'}, status=status.HTTP_200_OK)
        except Camera.DoesNotExist:
            log_event('WARNING', f"Camera closing request for user {user.username} failed. The camera does not exist.", module, user=user)
            return Response({'message': '摄像头不存在'}, status=status.HTTP_404_NOT_FOUND)

#---------获取所有minio检测任务图片----------
class ImageTaskViewSet(viewsets.ModelViewSet):
    # 过滤条件：creator = request.user.id
    def get_queryset(self):
        return ImageTask.objects.filter(creator=self.request.user.id).order_by('-id')
    serializer_class = ImageTaskSerializer
    permission_classes = [permissions.IsAuthenticated]

    # 上传检测图片任务
    def create(self, request, *args, **kwargs):
        module = 'UploadDetectionImageTask'
        user = request.user if hasattr(request, 'user') else None
        log_message = f"Processing image task upload for user {user.username}."
        log_event('INFO', log_message, module, user=user)

        # 检查请求中是否包含图片文件
        if 'image' not in request.FILES:
            log_event('WARNING', 'No image provided in the request.', module, user=user)
            return Response({'error': 'No image provided'}, status=status.HTTP_400_BAD_REQUEST)

        original_image = request.FILES['image']
        # 生成一个唯一的文件名
        # 使用上传者id作为目录
        user_id = request.user.id
        current_date = datetime.now().strftime("%Y%m%d")
        unique_id = str(uuid.uuid4().int % 1000000).zfill(6)
        # 修复路径分隔符问题并添加文件扩展名
        original_ext = Path(original_image.name).suffix  # 获取原始文件扩展名
        file_ext = original_ext if original_ext else '.png'  # 默认使用.png扩展名
        log_message = f"Original file extension: {original_ext}"
        log_event('INFO', log_message, module, user=user)

        # #上传原始图片
        bucket_name = 'ivm'
        original_name = f"taskImage/{user_id}/{current_date}/{current_date}_{unique_id}{file_ext}"
        log_message = f"Uploading original image to MinIO as {original_name}."
        log_event('INFO', log_message, module, user=user)

        # 将图片上传到 MinIO
        try:
            minio_client.put_object(
                bucket_name=bucket_name,
                object_name=original_name,
                data=original_image,
                length=original_image.size,
            )
            #下载回来
            image = minio_client.get_object(
                bucket_name=bucket_name,
                object_name=original_name,
            )
            log_message = f"Successfully uploaded original image to MinIO as {original_name}."
            log_event('INFO', log_message, module, user=user)
        except Exception as e:
            log_event('ERROR', f"Failed to upload original image to MinIO: {str(e)}", module, user=user)
            return Response({'error': f'上传原始图片无法链接到存储服务器: {str(e)}'},
                            status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        result_name = f"results/taskImage/{user_id}/{current_date}/{current_date}_{unique_id}{file_ext}"
        # 使用yolo进行检测
        log_event('INFO', f"Starting YOLO detection on {original_name}.", module, user=user)
        try:
            # 读取图片数据
            img_data = image.read()
            # 将图片数据转换为numpy数组
            nparr = np.frombuffer(img_data, np.uint8)
            # 对numpy数组进行解码，得到图像对象
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            #进行检测
            result_img = predict_and_detect_image(img)

            log_event('INFO', f"YOLO detection completed on {original_name}.", module, user=user)
        except Exception as e:
            log_event('ERROR', f"YOLO detection error on {original_name}: {str(e)}", module, user=user)
            # 若检测过程出现异常，返回错误信息
            return Response({'error': f'检测出现异常: {str(e)}'},
                            status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        log_event('INFO', f"Starting to upload result image to MinIO as {result_name}.", module, user=user)

        try:
            _, img_encoded = cv2.imencode('.jpg', result_img)  # 新增编码步骤
            img_bytes = img_encoded.tobytes()  # 生成字节数据
            processed_image = BytesIO(img_bytes)
            # 将结果图片上传到 MinIO
            minio_client.put_object(
                bucket_name=bucket_name,
                object_name=result_name,
                data=processed_image,
                length=len(img_bytes)  # 必须添加这个参数
            )

            serializer = self.serializer_class(data={
                'creator': request.user.id,
                'completed_at': timezone.now(),
                'original_path': "http://" + minio_endpoint + '/' + f"{bucket_name}/{original_name}",
                'result_path': "http://" + minio_endpoint + '/' + f"{bucket_name}/{result_name}",
                'image_size': len(img_bytes),
                # 可以根据需要添加其他字段
            })

            if serializer.is_valid():
                serializer.save()
                log_event('INFO', f"Result image uploaded to MinIO as {result_name}.", module, user=user)
                return Response(serializer.data, status=status.HTTP_201_CREATED)
            else:
                log_event('ERROR', f"Serializer error: {serializer.errors}", module, user=user)
                return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        except Exception as e:
            log_event('ERROR', f"Failed to upload result image to MinIO: {str(e)}", module, user=user)
            return Response({'error': '无法链接到存储服务器' + f'{e}'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class VideoTaskViewSet(viewsets.ModelViewSet):
    #过滤条件：creator = request.user.id
    def get_queryset(self):
        return VideoTask.objects.filter(creator=self.request.user.id).order_by('-id')
    serializer_class = VideoTaskSerializer
    permission_classes = [permissions.IsAuthenticated]

    def create(self, request, *args, **kwargs):
        module = 'VideoTaskCreateView'
        user = request.user if hasattr(request, 'user') else None

        log_event('INFO', f"Starting video task creation for user {user.username}.", module, user=user)

        # 检查请求中是否包含视频文件
        if 'video' not in request.FILES:
            log_event('WARNING', 'No video provided.', module, user=user)
            return Response({'error': '未提供视频文件'}, status=status.HTTP_400_BAD_REQUEST)

        video_file = request.FILES['video']
        log_event('INFO', f"Video file received: {video_file.name}", module, user=user)

        # 生成唯一文件名（使用类似图片任务的路径结构）
        user_id = request.user.id
        # user_id = 1  # 临时使用默认用户ID
        current_date = datetime.now().strftime("%Y%m%d")
        unique_id = str(uuid.uuid4().int % 1000000).zfill(6)
        file_ext = Path(video_file.name).suffix or '.mp4'
        video_name = f"taskVideo/{user_id}/{current_date}/{current_date}_{unique_id}{file_ext}"
        results_name = f"taskVideo/{user_id}/{current_date}/results_{current_date}_{unique_id}{file_ext}"
        cover_name = f"taskVideo/{user_id}/{current_date}/cover_{current_date}_{unique_id}.jpg"
        bucket_name = 'ivm'

        log_event('INFO', f"Uploading video to MinIO as {video_name}.", module, user=user)

        try:
            # 读取视频元数据
            video_bytes = video_file.read()
            cover_bytes = None

            # 使用OpenCV获取视频时长和封面
            with tempfile.NamedTemporaryFile(delete=False) as tmp:  # 修改1：防止文件被提前删除
                tmp.write(video_bytes)
                tmp.flush()  # 确保数据写入磁盘

                cap = cv2.VideoCapture(tmp.name)
                if not cap.isOpened():
                    raise Exception("无法打开视频文件")

                # 修改2：添加重试机制获取封面
                for _ in range(5):  # 最多尝试5帧
                    ret, frame = cap.read()
                    if ret:
                        _, buffer = cv2.imencode('.jpg', frame)
                        cover_bytes = buffer.tobytes()
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, _)  # 尝试下一帧

                # 获取视频元数据
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                video_time = int(frame_count / fps) if fps > 0 else 0
                cap.release()

            # 修改3：生成默认封面
            if not cover_bytes:
                default_cover = np.zeros((100, 100, 3), np.uint8)
                _, buffer = cv2.imencode('.jpg', default_cover)
                cover_bytes = buffer.tobytes()

            video_data = BytesIO(video_bytes)
            log_event('INFO', f"Starting to upload video to MinIO as {video_name}.", module, user=user)

            # 上传原始视频到MinIO
            minio_client.put_object(
                bucket_name=bucket_name,
                object_name=video_name,
                data=video_data,
                length=len(video_bytes)
            )
            log_event('INFO', f"Successfully uploaded video to MinIO as {video_name}.", module, user=user)

            # 上传封面图片
            if cover_bytes:
                minio_client.put_object(
                    bucket_name=bucket_name,
                    object_name=cover_name,
                    data=BytesIO(cover_bytes),
                    length=len(cover_bytes)
                )

            # 创建视频任务记录
            serializer = self.get_serializer(data={
                'creator': user_id,
                'started_at': timezone.now(),
                'original_path': f"http://{minio_endpoint}/{bucket_name}/{video_name}",
                'result_path': f"http://{minio_endpoint}/{bucket_name}/results/{results_name}",
                'video_size': f"{len(video_bytes) / 1024 / 1024:.2f}MB",
                'video_time': video_time,
                'cover_url': f"http://{minio_endpoint}/{bucket_name}/{cover_name}" if cover_bytes else None,
                'status': VideoTask.TaskStatus.PROCESSING
            })

            if serializer.is_valid():
                task = serializer.save()
                # 此处添加Celery异步任务调用
                process_video_task.delay(task.id, bucket_name, video_name, results_name)
                log_event('INFO', f"Video task created with ID {task.id}.", module, user=user)
                return Response(serializer.data, status=status.HTTP_201_CREATED)
            log_event('ERROR', f"Serializer error: {serializer.errors}", module, user=user)
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        except Exception as e:
            log_event('ERROR', f"Failed to upload video to MinIO: {str(e)}", module, user=user)
            return Response({'error': f'视频处理失败: {str(e)}'},
                            status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class LogViewSet(viewsets.ModelViewSet):
    permission_classes = [permissions.IsAuthenticated]
    serializer_class = LogSerializer
    pagination_class = LogPagination

    def get_queryset(self):
        queryset = Log.objects.all().order_by('-create_time')

        start_time_str = self.request.query_params.get('start_time')
        end_time_str = self.request.query_params.get('end_time')
        username = self.request.query_params.get('username')
        level = self.request.query_params.get('level')

        try:
            # 处理开始时间
            if start_time_str:
                if len(start_time_str) == 10:
                    # 处理纯日期格式（YYYY-MM-DD）
                    start_date = datetime.strptime(start_time_str, "%Y-%m-%d")
                    start_time = timezone.make_aware(start_date)
                else:
                    # 处理ISO格式（自动兼容含T或空格的情况）
                    naive_start = datetime.fromisoformat(start_time_str)
                    start_time = timezone.make_aware(naive_start)
                queryset = queryset.filter(create_time__gte=start_time)

            # 处理结束时间
            if end_time_str:
                if len(end_time_str) == 10:
                    # 处理纯日期格式（YYYY-MM-DD）
                    end_date = datetime.strptime(end_time_str, "%Y-%m-%d")
                    end_time = timezone.make_aware(end_date) + timedelta(days=1) - timedelta(microseconds=1)
                else:
                    # 处理ISO格式
                    naive_end = datetime.fromisoformat(end_time_str)
                    end_time = timezone.make_aware(naive_end)
                queryset = queryset.filter(create_time__lte=end_time)

        except ValueError as e:
            # 可选：记录错误或忽略参数
            print(f"无效的时间格式：{e}")
            pass  # 保持原查询，不应用错误的时间过滤

        # 其他过滤条件保持不变
        if username:
            queryset = queryset.filter(user__username__icontains=username)
        if level:
            queryset = queryset.filter(level=level.upper())

        return queryset

#框点,对摄像头
class PointCameraAreaView(APIView):
    permission_classes = [permissions.IsAuthenticated]
    def post(self, request, id=None):
        log_event('INFO', f"Processing point camera area request for camera {id}.", 'PointCameraAreaView', user=request.user)
        points_data = request.data.get('points')
        if not points_data:
            return Response({'msg': '未提供 points 数据'}, status=400)

        points = points_data
        #将points保存到Camera数据库
        try:
            camera = Camera.objects.get(id=id)
            camera.points = str(points)
            print(camera.points)
            # 关闭摄像头
            camera.status = Camera.CameraStatus.OFFLINE
            print(camera.status)
            camera.save()
            log_event('INFO', f"Camera {id} point area updated successfully.", 'PointCameraAreaView', user=request.user)

            return Response({'message': 'success'})
        except Camera.DoesNotExist:
            log_event('ERROR', f"Camera with ID {id} not found.", 'PointCameraAreaView', user=request.user)
            return Response({'error': f'未找到 ID 为 {id} 的摄像头'}, status=404)



class VehicleWarningImageViewSet(viewsets.ModelViewSet):
    serializer_class = VehicleWarningImageViewSerializer
    permission_classes = [permissions.IsAuthenticated]
    pagination_class = WarningImagePagination
    def get_queryset(self):
        queryset = VehicleWarningImage.objects.all().order_by('-id')
        start_time_str = self.request.query_params.get('start_time')
        end_time_str = self.request.query_params.get('end_time')
        camera_id = self.request.query_params.get('camera_id')
        is_read = self.request.query_params.get('is_read')
        if camera_id:
            queryset = queryset.filter(vehicle_detection__camera_id=camera_id)
        if is_read:
            is_read = True if is_read == 'true' else False
            queryset = queryset.filter(is_read=is_read)

        try:
            # 处理开始时间
            if start_time_str:
                if len(start_time_str) == 10:
                    # 处理纯日期格式（YYYY-MM-DD）
                    start_date = datetime.strptime(start_time_str, "%Y-%m-%d")
                    start_time = timezone.make_aware(start_date)
                else:
                    # 处理ISO格式（自动兼容含T或空格的情况）
                    naive_start = datetime.fromisoformat(start_time_str)
                    start_time = timezone.make_aware(naive_start)
                queryset = queryset.filter(create_time__gte=start_time)

            # 处理结束时间
            if end_time_str:
                if len(end_time_str) == 10:
                    # 处理纯日期格式（YYYY-MM-DD）
                    end_date = datetime.strptime(end_time_str, "%Y-%m-%d")
                    end_time = timezone.make_aware(end_date) + timedelta(days=1) - timedelta(microseconds=1)
                else:
                    # 处理ISO格式
                    naive_end = datetime.fromisoformat(end_time_str)
                    end_time = timezone.make_aware(naive_end)
                queryset = queryset.filter(create_time__lte=end_time)
        except ValueError as e:
            # 可选：记录错误或忽略参数
            print(f"无效的时间格式：{e}")
            pass  # 保持原查询，不应用错误的时间过滤

        return queryset



#道路结果数据
#分页，每次十条记录
class ResultDataViewSet(viewsets.ModelViewSet):
    serializer_class = ResultDataSerializer
    permission_classes = [permissions.IsAuthenticated]
    pagination_class = ResultDataPagination

    def get_queryset(self):
        # 从路径中获取 camera_id 参数
        queryset = ResultData.objects.all()
        camera_id = self.kwargs.get('camera_id')
        queryset = ResultData.objects.all().order_by('-id')
        if camera_id:
            # 根据 camera_id 过滤 ResultData 数据，并按 id 倒序排列
            queryset = ResultData.objects.filter(camera_id=camera_id).order_by('-id')

        start_time_str = self.request.query_params.get('start_time')
        end_time_str = self.request.query_params.get('end_time')
        try:
            # 处理开始时间
            if start_time_str:
                if len(start_time_str) == 10:
                    # 处理纯日期格式（YYYY-MM-DD）
                    start_date = datetime.strptime(start_time_str, "%Y-%m-%d")
                    start_time = timezone.make_aware(start_date)
                else:
                    # 处理ISO格式（自动兼容含T或空格的情况）
                    naive_start = datetime.fromisoformat(start_time_str)
                    start_time = timezone.make_aware(naive_start)
                queryset = queryset.filter(create_time__gte=start_time)

            # 处理结束时间
            if end_time_str:
                if len(end_time_str) == 10:
                    # 处理纯日期格式（YYYY-MM-DD）
                    end_date = datetime.strptime(end_time_str, "%Y-%m-%d")
                    end_time = timezone.make_aware(end_date) + timedelta(days=1) - timedelta(microseconds=1)
                else:
                    # 处理ISO格式
                    naive_end = datetime.fromisoformat(end_time_str)
                    end_time = timezone.make_aware(naive_end)
                queryset = queryset.filter(create_time__lte=end_time)
        except ValueError as e:
            # 可选：记录错误或忽略参数
            print(f"无效的时间格式：{e}")
            pass  # 保持原查询，不应用错误的时间过滤

        return queryset

#单一车辆信息
class VehicleDetectionViewSet(viewsets.ModelViewSet):
    permission_classes = [permissions.IsAuthenticated]
    serializer_class = VehicleDetectionSerializer
    # 分页查询
    pagination_class = VehicleDetectionPagination

    def get_queryset(self):
        queryset = VehicleDetection.objects.all().order_by('-id')

        # 获取过滤参数
        start_time_str = self.request.query_params.get('start_time')
        end_time_str = self.request.query_params.get('end_time')
        vehicle_type = self.request.query_params.get('vehicle_type')
        camera_id = self.request.query_params.get('camera_id')

        # 时间范围过滤
        start_time = None
        end_time = None
        try:
            # 新增日期格式处理
            if start_time_str:
                if len(start_time_str) == 10:  # 格式为 YYYY-MM-DD
                    start_time = timezone.make_aware(datetime.strptime(start_time_str, "%Y-%m-%d"))
                else:
                    start_time = timezone.make_aware(datetime.fromisoformat(start_time_str.replace('T', ' ')))

            if end_time_str:
                if len(end_time_str) == 10:  # 格式为 YYYY-MM-DD
                    end_time = timezone.make_aware(datetime.strptime(end_time_str, "%Y-%m-%d")) + timedelta(
                        days=1) - timedelta(microseconds=1)
                else:
                    end_time = timezone.make_aware(datetime.fromisoformat(end_time_str.replace('T', ' ')))

            if start_time and end_time:
                queryset = queryset.filter(vehicle_appearance_time__range=(start_time, end_time))
            elif start_time:
                queryset = queryset.filter(vehicle_appearance_time__gte=start_time)
            elif end_time:
                queryset = queryset.filter(vehicle_appearance_time__lte=end_time)

        except ValueError:
            # 处理日期格式错误
            start_time = None
            end_time = None

        # 车辆类型过滤
        if vehicle_type:
            queryset = queryset.filter(vehicle_type__icontains=vehicle_type)

        # 关联摄像头过滤
        if camera_id:
            try:
                camera_id = int(camera_id)
                queryset = queryset.filter(camera_id=camera_id)
            except ValueError:
                pass
        return queryset

class MonitorPlaybackViewSet(viewsets.ModelViewSet):
    permission_classes = [permissions.IsAuthenticated]
    serializer_class = MonitorPlaybackSerializer
    pagination_class = MonitorPlaybackPagination
    def get_queryset(self):
        # 从路径中获取 camera_id 参数
        queryset = MonitorPlayback.objects.all()
        camera_id = self.request.query_params.get('camera_id')
        queryset = MonitorPlayback.objects.all().order_by('-id')
        if camera_id:
            # 根据 camera_id 过滤 ResultData 数据，并按 id 倒序排列
            queryset = MonitorPlayback.objects.filter(camera_id=camera_id).order_by('-id')

        start_time_str = self.request.query_params.get('start_time')
        end_time_str = self.request.query_params.get('end_time')
        try:
            # 处理开始时间
            if start_time_str:
                if len(start_time_str) == 10:
                    # 处理纯日期格式（YYYY-MM-DD）
                    start_date = datetime.strptime(start_time_str, "%Y-%m-%d")
                    start_time = timezone.make_aware(start_date)
                else:
                    # 处理ISO格式（自动兼容含T或空格的情况）
                    naive_start = datetime.fromisoformat(start_time_str)
                    start_time = timezone.make_aware(naive_start)
                queryset = queryset.filter(create_time__gte=start_time)

            # 处理结束时间
            if end_time_str:
                if len(end_time_str) == 10:
                    # 处理纯日期格式（YYYY-MM-DD）
                    end_date = datetime.strptime(end_time_str, "%Y-%m-%d")
                    end_time = timezone.make_aware(end_date) + timedelta(days=1) - timedelta(microseconds=1)
                else:
                    # 处理ISO格式
                    naive_end = datetime.fromisoformat(end_time_str)
                    end_time = timezone.make_aware(naive_end)
                queryset = queryset.filter(create_time__lte=end_time)
        except ValueError as e:
            # 可选：记录错误或忽略参数
            print(f"无效的时间格式：{e}")
            pass  # 保持原查询，不应用错误的时间过滤

        return queryset


class ReservationViewSet(viewsets.ModelViewSet):
    permission_classes = [permissions.IsAuthenticated]
    serializer_class = ReservationSerializer
    queryset = Reservation.objects.all()

    def create(self, request, *args, **kwargs):
        # 没有 creator 字段，这里可以考虑关联预约人
        if 'Driver' not in request.data and request.user:
            try:
                driver_user = DriverUser.objects.get(user=request.user)
                request.data['Driver'] = driver_user.id
            except DriverUser.DoesNotExist:
                pass
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        self.perform_create(serializer)
        headers = self.get_success_headers(serializer.data)
        return Response(serializer.data, status=status.HTTP_201_CREATED, headers=headers)

    @action(detail=True, methods=['post'], permission_classes=[permissions.IsAdminUser])
    def permit(self, request, pk=None):
        """管理员审核通过"""
        reservation = self.get_object()
        reservation.reservation_status = Reservation.ReservationStatus.APPROVED
        reservation.processed_time = timezone.now()
        reservation.processed_by = request.user
        reservation.save()
        serializer = self.get_serializer(reservation)
        return Response(serializer.data, status=status.HTTP_200_OK)

    @action(detail=True, methods=['post'], permission_classes=[permissions.IsAdminUser])
    def forbid(self, request, pk=None):
        """管理员拒绝申请"""
        reservation = self.get_object()
        reservation.reservation_status = Reservation.ReservationStatus.REJECTED
        reservation.processed_time = timezone.now()
        reservation.processed_by = request.user
        if 'feedback' in request.data:
            reservation.feedback = request.data['feedback']
        reservation.save()
        serializer = self.get_serializer(reservation)
        return Response(serializer.data, status=status.HTTP_200_OK)


