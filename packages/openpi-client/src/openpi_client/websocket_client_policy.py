import logging
import time
from typing import Dict, Optional, Tuple

from typing_extensions import override
import websockets.sync.client

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """通过WebSocket与服务器通信实现策略接口的客户端类。

    参考WebsocketPolicyServer的对应服务器实现。
    """

    def __init__(self, host: str = "0.0.0.0", port: Optional[int] = None, api_key: Optional[str] = None) -> None:
        # 处理WebSocket连接URI
        if host.startswith("ws"):  # 如果host已经是完整的WebSocket地址
            self._uri = host
        else:  # 否则构造完整的ws://host地址
            self._uri = f"ws://{host}"
            
        # 如果有端口号，添加到URI中
        if port is not None:
            self._uri += f":{port}"
            
        # 初始化消息打包器和API密钥
        self._packer = msgpack_numpy.Packer()  # 用于序列化/反序列化消息
        self._api_key = api_key  # 可选的API密钥用于身份验证
        
        # 连接到服务器并获取服务器元数据
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        """获取服务器返回的元数据信息"""
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        """等待并建立WebSocket连接的辅助方法
        
        返回:
            (连接对象, 服务器元数据字典)
        """
        logging.info(f"正在等待服务器连接: {self._uri}...")
        while True:
            try:
                # 如果需要API密钥，构建认证头
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                
                # 建立WebSocket连接
                conn = websockets.sync.client.connect(
                    self._uri,  # WebSocket服务器地址
                    compression=None,  # 禁用压缩
                    max_size=None,  # 不限制消息大小
                    additional_headers=headers  # 可选的认证头
                )
                
                # 连接建立后立即接收服务器发送的元数据
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                # 连接被拒绝，等待5秒后重试
                logging.info("仍在等待服务器响应...")
                time.sleep(5)

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        """发送观测数据到服务器并接收推理结果
        
        Args:
            obs: 观测数据字典
            
        Returns:
            服务器返回的动作数据字典
            
        Raises:
            RuntimeError: 当服务器返回字符串（错误消息）时
        """
        # 将观测数据序列化为二进制格式
        data = self._packer.pack(obs)
        
        # 发送序列化的观测数据
        self._ws.send(data)
        
        # 接收服务器响应
        response = self._ws.recv()
        
        # 如果响应是字符串类型，说明是错误消息
        if isinstance(response, str):
            raise RuntimeError(f"推理服务器返回错误:\n{response}")
            
        # 反序列化二进制响应为字典
        return msgpack_numpy.unpackb(response)

    @override
    def reset(self) -> None:
        """重置策略状态（当前实现为空）"""
        pass