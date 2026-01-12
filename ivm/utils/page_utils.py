#分页配置类
from rest_framework.pagination import PageNumberPagination
"""
使用示例：
基础分页：/logs/ （默认返回第1页，每页20条）
指定页码：/logs/?page=3
自定义页大小：/logs/?page=2&page_size=50
"""
class LogPagination(PageNumberPagination):
    page_size = 20
    page_query_param = 'page'
    page_size_query_param = 'page_size'
    max_page_size = 100

class ResultDataPagination(PageNumberPagination):
    page_size = 10  #最新十条
    page_query_param = 'page'
    page_size_query_param = 'page_size'
    max_page_size = 100

class VehicleDetectionPagination(PageNumberPagination):
    page_size = 20  #最新20条
    page_query_param = 'page'
    page_size_query_param = 'page_size'
    max_page_size = 100

class WarningImagePagination(PageNumberPagination):
    page_size = 20  #最新20条
    page_query_param = 'page'
    page_size_query_param = 'page_size'
    max_page_size = 100

class MonitorPlaybackPagination(PageNumberPagination):
    page_size = 20  #最新20条
    page_query_param = 'page'
    page_size_query_param = 'page_size'
    max_page_size = 100