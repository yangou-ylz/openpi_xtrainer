import dataclasses
import enum
import logging
import pathlib
import time

import numpy as np
from openpi_client import websocket_client_policy as _websocket_client_policy
import polars as pl
import rich
import tqdm
import tyro

# 获取当前模块的日志记录器
logger = logging.getLogger(__name__)


class EnvMode(enum.Enum):
    """支持的环境模式枚举"""
    ALOHA = "aloha"  # 真实ALOHA机器人环境
    ALOHA_SIM = "aloha_sim"  # ALOHA模拟器环境
    DROID = "droid"  # DROID机器人数据集环境
    LIBERO = "libero"  # LIBERO多任务学习环境


@dataclasses.dataclass
class Args:
    """命令行参数配置类"""
    host: str = "0.0.0.0"  # 服务器主机地址
    port: int | None = 8000  # 服务器端口，如果为None则使用默认端口
    api_key: str | None = None  # 服务器API密钥
    num_steps: int = 20  # 策略运行的步数
    timing_file: pathlib.Path | None = None  # 保存计时数据到parquet文件的路径
    env: EnvMode = EnvMode.ALOHA_SIM  # 运行策略的环境，默认为ALOHA模拟器


class TimingRecorder:
    """计时记录器，记录不同键的时间测量值"""
    def __init__(self) -> None:
        # 存储计时数据的字典，键为测量名称，值为时间列表
        self._timings: dict[str, list[float]] = {}

    def record(self, key: str, time_ms: float) -> None:
        """为指定键记录一个计时测量值
        
        Args:
            key: 计时键名称
            time_ms: 时间（毫秒）
        """
        if key not in self._timings:
            self._timings[key] = []
        self._timings[key].append(time_ms)

    def get_stats(self, key: str) -> dict[str, float]:
        """获取指定键的统计信息
        
        Args:
            key: 计时键名称
        
        Returns:
            dict: 包含均值、标准差、百分位数等的统计字典
        """
        times = self._timings[key]
        return {
            "mean": float(np.mean(times)),  # 平均值
            "std": float(np.std(times)),  # 标准差
            "p25": float(np.quantile(times, 0.25)),  # 25%分位数
            "p50": float(np.quantile(times, 0.50)),  # 50%分位数（中位数）
            "p75": float(np.quantile(times, 0.75)),  # 75%分位数
            "p90": float(np.quantile(times, 0.90)),  # 90%分位数
            "p95": float(np.quantile(times, 0.95)),  # 95%分位数
            "p99": float(np.quantile(times, 0.99)),  # 99%分位数
        }

    def print_all_stats(self) -> None:
        """以简洁格式打印所有键的统计信息"""
        # 创建富文本表格
        table = rich.table.Table(
            title="[bold blue]计时统计[/bold blue]",
            show_header=True,
            header_style="bold white",
            border_style="blue",
            title_justify="center",
        )

        # 添加指标列
        table.add_column("指标", style="cyan", justify="left", no_wrap=True)

        # 添加统计列
        stat_columns = [
            ("均值", "yellow", "mean"),
            ("标准差", "yellow", "std"),
            ("P25", "magenta", "p25"),
            ("P50", "magenta", "p50"),
            ("P75", "magenta", "p75"),
            ("P90", "magenta", "p90"),
            ("P95", "magenta", "p95"),
            ("P99", "magenta", "p99"),
        ]

        for name, style, _ in stat_columns:
            table.add_column(name, justify="right", style=style, no_wrap=True)

        # 为每个指标添加行
        for key in sorted(self._timings.keys()):
            stats = self.get_stats(key)
            values = [f"{stats[key]:.1f}" for _, _, key in stat_columns]
            table.add_row(key, *values)

        # 打印表格
        console = rich.console.Console(width=None, highlight=True)
        console.print(table)

    def write_parquet(self, path: pathlib.Path) -> None:
        """将计时数据保存到parquet文件
        
        Args:
            path: 保存路径
        """
        logger.info(f"将计时数据写入 {path}")
        frame = pl.DataFrame(self._timings)  # 创建Polars DataFrame
        path.parent.mkdir(parents=True, exist_ok=True)  # 确保父目录存在
        frame.write_parquet(path)  # 写入parquet文件


def main(args: Args) -> None:
    """主函数：运行策略测试
    
    Args:
        args: 命令行参数对象
    """
    # 根据环境选择对应的观测生成函数
    obs_fn = {
        EnvMode.ALOHA: _random_observation_aloha,
        EnvMode.ALOHA_SIM: _random_observation_aloha,
        EnvMode.DROID: _random_observation_droid,
        EnvMode.LIBERO: _random_observation_libero,
    }[args.env]

    # 创建WebSocket客户端策略
    policy = _websocket_client_policy.WebsocketClientPolicy(
        host=args.host,
        port=args.port,
        api_key=args.api_key,
    )
    logger.info(f"服务器元数据: {policy.get_server_metadata()}")

    # 发送几个观测以确保模型加载完成
    for _ in range(2):
        policy.infer(obs_fn())

    timing_recorder = TimingRecorder()  # 创建计时记录器

    # 运行策略指定步数
    for _ in tqdm.trange(args.num_steps, desc="运行策略"):
        inference_start = time.time()  # 记录推理开始时间
        action = policy.infer(obs_fn())  # 调用策略推理
        # 记录客户端推理时间
        timing_recorder.record("client_infer_ms", 1000 * (time.time() - inference_start))
        
        # 记录服务器计时信息
        for key, value in action.get("server_timing", {}).items():
            timing_recorder.record(f"server_{key}", value)
        
        # 记录策略计时信息
        for key, value in action.get("policy_timing", {}).items():
            timing_recorder.record(f"policy_{key}", value)

    # 打印所有统计信息
    timing_recorder.print_all_stats()

    # 如果指定了计时文件路径，保存到parquet文件
    if args.timing_file is not None:
        timing_recorder.write_parquet(args.timing_file)


def _random_observation_aloha() -> dict:
    """生成ALOHA环境的随机观测
    
    Returns:
        dict: 包含状态、图像和提示词的观测字典
    """
    return {
        "state": np.ones((14,)),  # 14维状态向量
        "images": {
            "cam_high": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),  # 顶部摄像头图像
            "cam_low": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),  # 底部摄像头图像
            "cam_left_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),  # 左腕摄像头图像
            "cam_right_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),  # 右腕摄像头图像
        },
        "prompt": "do something",  # 默认提示词
    }


def _random_observation_droid() -> dict:
    """生成DROID环境的随机观测
    
    Returns:
        dict: 包含图像、关节位置、夹爪位置和提示词的观测字典
    """
    return {
        "observation/exterior_image_1_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),  # 外部摄像头图像
        "observation/wrist_image_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),  # 腕部摄像头图像
        "observation/joint_position": np.random.rand(7),  # 关节位置
        "observation/gripper_position": np.random.rand(1),  # 夹爪位置
        "prompt": "do something",  # 默认提示词
    }


def _random_observation_libero() -> dict:
    """生成LIBERO环境的随机观测
    
    Returns:
        dict: 包含状态、图像、腕部图像和提示词的观测字典
    """
    return {
        "observation/state": np.random.rand(8),  # 状态向量
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),  # 主摄像头图像
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),  # 腕部摄像头图像
        "prompt": "do something",  # 默认提示词
    }


if __name__ == "__main__":
    # 设置日志级别为INFO
    logging.basicConfig(level=logging.INFO)
    # 解析命令行参数并运行主函数
    main(tyro.cli(Args))