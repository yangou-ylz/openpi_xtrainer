import dataclasses
import enum
import logging
import socket

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """支持的环境模式枚举"""
    ALOHA = "aloha"  # 真实ALOHA机器人环境
    ALOHA_SIM = "aloha_sim"  # ALOHA模拟器环境
    DROID = "droid"  # DROID机器人数据集环境
    LIBERO = "libero"  # LIBERO多任务学习环境


@dataclasses.dataclass
class Checkpoint:
    """策略检查点配置类，用于从训练好的检查点加载策略"""
    config: str  # 训练配置名称，如"pi0_aloha_sim"
    dir: str  # 检查点目录路径，如"checkpoints/pi0_aloha_sim/exp/10000"


@dataclasses.dataclass
class Default:
    """默认策略配置类，表示使用指定环境的默认策略"""


@dataclasses.dataclass
class Args:
    """策略服务器启动参数配置类"""
    env: EnvMode = EnvMode.ALOHA_SIM  # 服务策略的环境，默认为ALOHA模拟器
    
    # 默认提示词，当数据中没有"prompt"键或模型没有默认提示词时使用
    default_prompt: str | None = None
    
    port: int = 8000  # 服务器监听端口，默认为8000
    record: bool = False  # 是否记录策略行为用于调试
    
    # 策略加载方式，如果未提供则使用环境的默认策略
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# 为每个环境定义的默认检查点映射
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",  # ALOHA真实机器人的训练配置
        dir="gs://openpi-assets/checkpoints/pi05_base",  # 云端检查点路径
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",  # ALOHA模拟器的训练配置
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",  # 云端检查点路径
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",  # DROID数据集的训练配置
        dir="gs://openpi-assets/checkpoints/pi05_droid",  # 云端检查点路径
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",  # LIBERO多任务学习的训练配置
        dir="gs://openpi-assets/checkpoints/pi05_libero",  # 云端检查点路径
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """为指定环境创建默认策略
    
    Args:
        env: 环境模式
        default_prompt: 默认提示词，可选
    
    Returns:
        _policy.Policy: 创建的策略实例
    
    Raises:
        ValueError: 当环境不受支持时
    """
    # 从默认检查点映射中获取对应环境的检查点配置
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        # 使用训练配置和检查点目录创建训练好的策略
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config),  # 获取训练配置
            checkpoint.dir,  # 检查点目录
            default_prompt=default_prompt,  # 默认提示词
        )
    # 如果环境不在默认映射中，抛出异常
    raise ValueError(f"不支持的环境模式: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """根据参数创建策略
    
    Args:
        args: 命令行参数对象
    
    Returns:
        _policy.Policy: 创建的策略实例
    """
    # 根据策略加载方式的选择进行模式匹配
    match args.policy:
        case Checkpoint():  # 如果指定了检查点配置
            return _policy_config.create_trained_policy(
                _config.get_config(args.policy.config),  # 从参数获取训练配置
                args.policy.dir,  # 从参数获取检查点目录
                default_prompt=args.default_prompt,  # 从参数获取默认提示词
            )
        case Default():  # 如果使用默认策略
            return create_default_policy(args.env, default_prompt=args.default_prompt)


def main(args: Args) -> None:
    """主函数：创建策略并启动WebSocket服务器
    
    Args:
        args: 命令行参数对象
    """
    # 1. 根据参数创建策略
    policy = create_policy(args)
    
    # 2. 获取策略的元数据
    policy_metadata = policy.metadata

    # 3. 如果需要记录策略行为，包装策略为记录器
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")  # 记录到policy_records目录

    # 4. 获取本地主机名和IP地址用于日志记录
    hostname = socket.gethostname()  # 主机名
    local_ip = socket.gethostbyname(hostname)  # IP地址
    logging.info("创建服务器 (主机名: %s, IP地址: %s)", hostname, local_ip)

    # 5. 创建WebSocket策略服务器
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,  # 策略实例
        host="0.0.0.0",  # 监听所有网络接口
        port=args.port,  # 端口号
        metadata=policy_metadata,  # 策略元数据
    )
    
    # 6. 启动服务器，永久运行
    server.serve_forever()


if __name__ == "__main__":
    # 设置日志级别为INFO，强制重新配置
    logging.basicConfig(level=logging.INFO, force=True)
    
    # 使用tyro解析命令行参数并启动主函数
    main(tyro.cli(Args))