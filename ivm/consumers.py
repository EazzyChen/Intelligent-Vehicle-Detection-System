import json
import asyncio

from asgiref.sync import sync_to_async
from channels.generic.websocket import AsyncWebsocketConsumer

from ivm.utils.redis_utils import redis_client


# 连接 Redis
# WebSocket 消费者
class VideoConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        self.camera_id = self.scope['url_route']['kwargs']['camera_id']
        await self.accept()
        # 启动异步任务，从 Redis 队列获取图像数据并发送给前端
        asyncio.create_task(self.send_video_frames())

    async def send_video_frames(self):
        while True:
            try:
                # 从 Redis 队列获取检测后的帧
                frame_base64 = await sync_to_async(redis_client.lpop)(f'camera_{self.camera_id}')
                if frame_base64:
                    # 向前端发送检测后的帧
                    await self.send(text_data=json.dumps({
                        'frame': frame_base64.decode('utf-8')
                    }))
                # 每隔一段时间获取一次数据
                await asyncio.sleep(0.08)
            except Exception as e:
                print(f"Error sending video frames: {e}")
                break

    async def disconnect(self, close_code):
        pass