from django.urls import path, include
from .views import *
from rest_framework.routers import DefaultRouter
from django.urls import path

app_name = 'ivm'
router = DefaultRouter()
router.register(r'users', UserManageViewSet , basename='users')
router.register(r'me',MeViewSet,basename='me')
router.register(r'cameras', CameraViewSet, basename='cameras')
router.register(r'imageTasks', ImageTaskViewSet, basename='imageTasks')
router.register(r'videoTasks', VideoTaskViewSet, basename='videoTasks')
router.register(r'logs', LogViewSet, basename='logs')
router.register(r'resultData/(?P<camera_id>\d+)', ResultDataViewSet, basename='resultdata')
router.register(r'vehicleWarningImages',VehicleWarningImageViewSet,basename='vehicleWarningImages')
router.register(r'vehicleDetections',VehicleDetectionViewSet,basename='vehicleDetections')
router.register(r'monitorPlaybacks',MonitorPlaybackViewSet,basename='monitorPlaybacks')
urlpatterns = [
    path('', include(router.urls)),
    path('login/', LoginView.as_view(), name='login'),
    path('test/', TestView.as_view(), name='test'),
    path('tools/sendEmailCode/',SendEmailCodeView.as_view(), name='sendEmailCode'),
    path('tools/changeEmailByCode/',ChangeEmailByCodeView.as_view(), name='checkEmailCode'),
    path('loginByEmail/',LoginByEmailView.as_view(), name='LoginByEmail'),
    path('pointCameraArea/<int:id>/',PointCameraAreaView.as_view(),name='pointArea')
]