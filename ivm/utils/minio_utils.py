#配置minio
import minio
from django.conf import settings

minio_endpoint = settings.MINIO_ENDPOINT
minio_client = minio.Minio(
    endpoint = settings.MINIO_ENDPOINT,
    secure=False
)
