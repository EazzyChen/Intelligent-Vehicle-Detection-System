#自动生成token，不管是数据库管理创建用户还是请求创建用户、、
from django.db.models.signals import post_save
from django.dispatch import receiver
from rest_framework.authtoken.models import Token
from .models import User

@receiver(post_save, sender=User)
# 定义一个信号接收器函数，当 User 模型的实例保存后触发此函数
def create_auth_token(sender, instance=None, created=False, **kwargs):

    # 检查是否是新创建的用户实例
    if created:
        # 如果是新创建的用户，则为该用户生成一个认证 Token
        # 如果该用户已经有 Token，则直接获取；如果没有，则创建一个新的 Token
        Token.objects.get_or_create(user=instance)
