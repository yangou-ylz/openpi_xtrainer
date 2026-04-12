import asyncio
import http
import logging
import time
import traceback

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server
import websockets.frames

# 获取当前模块的日志记录器
logger = logging.getLogger(__name__)


class WebsocketPolicyServer:
    """通过WebSocket协议提供策略服务，参考websocket_client_policy.py中的客户端实现。

    目前仅实现了`load`和`infer`方法。
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: dict | None = None,
    ) -> None:
        """初始化WebSocket策略服务器
        
        Args:
            policy: 要服务的策略对象
            host: 服务器绑定的主机地址，默认为所有网络接口
            port: 服务器监听的端口
            metadata: 策略的元数据字典
        """
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        # 设置websockets.server的日志级别为INFO
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        """启动服务器，永久运行"""
        asyncio.run(self.run())

    async def run(self):
        """运行WebSocket服务器的主异步函数"""
        # 创建WebSocket服务器实例
        async with _server.serve(
            self._handler,  # 连接处理函数
            self._host,     # 绑定主机
            self._port,     # 绑定端口
            compression=None,  # 禁用压缩
            max_size=None,  # 不限制消息大小
            process_request=_health_check,  # 请求处理回调
        ) as server:
            # 永久运行服务器
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection):
        """处理单个WebSocket连接的异步函数
        
        Args:
            websocket: WebSocket服务器连接对象
        """
        # 记录新连接建立
        logger.info(f"Connection from {websocket.remote_address} opened")
        
        # 创建消息打包器
        packer = msgpack_numpy.Packer()

        # 发送策略元数据给客户端
        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None
        # 主循环：持续接收观测并返回动作
        while True:
            try:
                # 记录循环开始时间
                start_time = time.monotonic()
                
                # 接收客户端发送的观测数据
                obs = msgpack_numpy.unpackb(await websocket.recv())

                # 调用策略进行推理
                infer_time = time.monotonic()
                action = self._policy.infer(obs)
                infer_time = time.monotonic() - infer_time

                # 在动作中添加服务器计时信息
                action["server_timing"] = {
                    "infer_ms": infer_time * 1000,  # 推理时间（毫秒）
                }
                if prev_total_time is not None:
                    # 包含上一次循环的总时间
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                # 发送动作给客户端
                await websocket.send(packer.pack(action))
                
                # 更新上一次循环的总时间
                prev_total_time = time.monotonic() - start_time

            except websockets.ConnectionClosed:
                # 连接正常关闭
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                # 发生异常，发送错误信息给客户端
                await websocket.send(traceback.format_exc())
                # 关闭连接
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                # 重新抛出异常以便记录
                raise


def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    """处理健康检查请求
    
    Args:
        connection: 服务器连接对象
        request: HTTP请求对象
    
    Returns:
        如果是健康检查请求，返回HTTP 200响应；否则返回None继续正常处理
    """
    if request.path == "/healthz":
        # 对/healthz路径返回200 OK
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    # 非健康检查请求，返回None继续正常处理
    return None