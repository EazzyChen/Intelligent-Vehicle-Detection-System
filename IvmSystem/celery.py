import os
from celery import Celery
#启动命令
#celery -A IvmSystem worker -l info -P eventlet
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'IvmSystem.settings')

app = Celery('IvmSystem')
app.config_from_object('django.conf:settings', namespace='CELERY')
app.autodiscover_tasks()
