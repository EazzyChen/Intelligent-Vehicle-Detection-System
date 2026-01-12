# permissions.py
from rest_framework.permissions import BasePermission
from ..models import User

class IsAdmin(BasePermission):
    """
    自定义权限类
    """
    def has_permission(self, request, view):
        return bool(request.user and request.user.role == 'ADMIN')

class IsOperator(BasePermission):
    def has_permission(self, request, view):
        return bool(request.user and request.user.role == 'ADMIN') or bool(request.user and request.user.role == 'OPERATOR')