#!/usr/bin/env python3
"""Xtrainer机器人的本地pi0.5推理运行器。

此脚本重用examples/xtrainer.py中的机器人状态读取器、四摄像头流式采集器和安全动作执行逻辑。
它含有与openpi策略服务器通信的本地WebSocket客户端。

推荐的服务端启动命令示例：
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py \
  policy:checkpoint \
  --policy.config=pi05_snack_lora_4cam \
  --policy.dir=/data2/chaijin/checkpoints/pi05_snack_lora_4cam/<exp_name>/<step> \
  --default_prompt="from snack cabinet grab red kebike into the yellow desk with right hand"
"""

from __future__ import annotations

import argparse
import logging
import queue
import sys
import time
from datetime import datetime
from logging.handlers import QueueHandler
from logging.handlers import QueueListener
from logging.handlers import RotatingFileHandler
from pathlib import Path

import cv2
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy

# 设置模块导入路径
THIS_FILE = Path(__file__).resolve()
EXAMPLES_DIR = THIS_FILE.parents[1]  # 向上两级到examples目录
REPO_ROOT = THIS_FILE.parents[2]     # 向上三级到项目根目录
for path in (str(EXAMPLES_DIR), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

# 从xtrainer模块导入所需组件
from xtrainer import BridgeArgs
from xtrainer import CameraStreamer
from xtrainer import RobotActionPlayer
from xtrainer import XtrainerRobotController
from xtrainer import load_ini_data_camera

# 默认任务提示词
DEFAULT_PROMPT = "from snack cabinet grab red kebike into the yellow desk with right hand"
DEFAULT_LOG_DIR = THIS_FILE.parent / "logs"


def setup_async_logger(log_dir: Path) -> tuple[logging.Logger, QueueListener, Path]:
    """配置异步文件日志。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"inference_xtrainer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logger = logging.getLogger("inference_xtrainer")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False

    log_queue: queue.Queue[logging.LogRecord] = queue.Queue(maxsize=1000)
    queue_handler = QueueHandler(log_queue)
    queue_handler.setLevel(logging.DEBUG)
    logger.addHandler(queue_handler)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=20 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    listener = QueueListener(log_queue, file_handler, respect_handler_level=True)
    listener.start()
    return logger, listener, log_path


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser()
    # 模型服务器相关参数
    parser.add_argument("--host", default="127.0.0.1", help="openpi策略服务器主机地址")
    parser.add_argument("--port", type=int, default=8000, help="openpi策略服务器端口")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="发送给策略的任务提示词")
    parser.add_argument("--image-size", type=int, default=224, help="策略输入图像尺寸")
    
    # 推理规划相关参数
    parser.add_argument(
        "--replan-steps",
        type=int,
        default=5,
        help="每次预测后执行的动作步数，之后重新规划",
    )
    parser.add_argument("--warmup-steps", type=int, default=2, help="预热推理调用的次数")
    
    # 机器人控制相关参数
    parser.add_argument("--robot-host", default="127.0.0.1", help="xtrainer机器人控制主机")
    parser.add_argument("--robot-port", type=int, default=6001, help="xtrainer机器人控制端口")
    parser.add_argument("--control-freq", type=float, default=15.0, help="控制频率(Hz)")
    parser.add_argument("--speed-scale", type=float, default=1.0, help="动作回放速度缩放因子")
    parser.add_argument("--frame-sleep", type=float, default=0.0, help="每帧动作执行后的额外休眠时间")
    parser.add_argument("--action-delay", type=float, default=0.0, help="每帧动作执行前的延迟时间")
    parser.add_argument("--skip-init", action="store_true", help="跳过移动到初始姿态")
    parser.add_argument("--dry-run", action="store_true", help="仅运行推理，不向机器人发送动作")
    parser.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help="运行日志目录，默认写到examples/Xtrainer/logs",
    )
    parser.add_argument(
        "--debug-dump",
        action="store_true",
        help="打印observation和result的键名、shape、dtype以及前两帧动作值",
    )
    return parser.parse_args()


def bgr_to_policy_image(image_bgr: np.ndarray, image_size: int) -> np.ndarray:
    """将BGR图像转换为策略输入格式
    
    Args:
        image_bgr: BGR格式的输入图像
        image_size: 目标图像尺寸
        
    Returns:
        处理后的RGB图像，形状为(3, image_size, image_size)，数据类型uint8
    """
    # BGR转RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    # 调整大小并填充
    image_rgb = image_tools.resize_with_pad(image_rgb, image_size, image_size)
    # 转换为uint8类型
    image_rgb = image_tools.convert_to_uint8(image_rgb)
    # 转置为(C, H, W)格式
    return np.transpose(image_rgb, (2, 0, 1)).astype(np.uint8)


def build_observation(
    state: np.ndarray,
    top_bgr: np.ndarray,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    bottom_bgr: np.ndarray,
    prompt: str,
    image_size: int,
) -> dict:
    """构建策略观察数据字典
    
    Args:
        state: 机器人关节状态，形状应为(14,)
        top_bgr: 顶部摄像头BGR图像
        left_bgr: 左腕摄像头BGR图像
        right_bgr: 右腕摄像头BGR图像
        bottom_bgr: 底部摄像头BGR图像
        prompt: 任务提示词
        image_size: 图像目标尺寸
        
    Returns:
        包含状态、图像和提示词的观察字典
    """
    if state.shape != (14,):
        raise ValueError(f"期望状态形状(14,)，实际得到{state.shape}")

    return {
        "state": state.astype(np.float32),  # 关节状态
        "images": {
            "cam_high": bgr_to_policy_image(top_bgr, image_size),        # 顶部摄像头
            "cam_low": bgr_to_policy_image(bottom_bgr, image_size),      # 底部摄像头
            "cam_left_wrist": bgr_to_policy_image(left_bgr, image_size), # 左腕摄像头
            "cam_right_wrist": bgr_to_policy_image(right_bgr, image_size), # 右腕摄像头
        },
        "prompt": prompt,  # 任务提示词
    }


class LocalInferenceRunner:
    """本地推理运行器，管理机器人控制、图像采集和策略推理"""
    def __init__(self, args: argparse.Namespace):
        """初始化推理运行器
        
        Args:
            args: 命令行参数
        """
        self.args = args
        self.logger, self.log_listener, self.log_path = setup_async_logger(Path(args.log_dir))
        self.controller: XtrainerRobotController | None = None
        self._print_and_log(f"日志文件: {self.log_path}")
        self.logger.info(
            "运行参数: host=%s port=%s robot_host=%s robot_port=%s control_freq=%.3f dry_run=%s replan_steps=%s warmup_steps=%s image_size=%s debug_dump=%s",
            args.host,
            args.port,
            args.robot_host,
            args.robot_port,
            args.control_freq,
            args.dry_run,
            args.replan_steps,
            args.warmup_steps,
            args.image_size,
            args.debug_dump,
        )
        
        # 如果非干跑模式，初始化机器人控制器
        if not args.dry_run:
            self._print_and_log("初始化机器人控制器...")
            self.controller = XtrainerRobotController(
                control_freq=args.control_freq,
                robot_host=args.robot_host,
                robot_port=args.robot_port,
                frame_sleep=args.frame_sleep,
            )
            if not args.skip_init:
                self._print_and_log("移动到初始姿态...")
                self.controller.move_to_init_pose()  # 移动到初始姿态
        else:
            self._print_and_log("dry-run模式：不会向机器人下发动作")

        # 创建桥接参数对象
        bridge_args = BridgeArgs(
            robot_host=args.robot_host,
            robot_port=args.robot_port,
            control_freq=args.control_freq,
            speed_scale=args.speed_scale,
            frame_sleep=args.frame_sleep,
            action_delay=args.action_delay,
            skip_init=args.skip_init,
            dry_run=args.dry_run,
        )
        # 创建动作播放器
        self.player = RobotActionPlayer(self.controller, bridge_args)
        self.logger.info("动作播放器初始化完成")

        # 加载摄像头配置并启动流式采集
        self._print_and_log("加载摄像头配置并启动视频流...")
        camera_cfg = load_ini_data_camera()
        self.camera_streamer = CameraStreamer(camera_cfg)
        self.camera_streamer.start()
        self.logger.info("摄像头流已启动")

        # 创建WebSocket策略客户端
        self._print_and_log(f"连接策略客户端: {args.host}:{args.port}")
        self.policy_client = websocket_client_policy.WebsocketClientPolicy(
            host=args.host,
            port=args.port,
        )
        self.logger.info("推理运行器初始化完成")

    def _print_and_log(self, message: str, *args: object, level: int = logging.INFO) -> None:
        """同时打印到终端并异步写入日志文件。"""
        text = message % args if args else message
        print(text)
        self.logger.log(level, message, *args)

    def _log_exception(self, message: str, *args: object) -> None:
        """记录异常并保留traceback。"""
        text = message % args if args else message
        print(text)
        self.logger.exception(message, *args)

    def _iter_debug_items(self, prefix: str, value: object):
        """递归展开调试打印项。"""
        if isinstance(value, dict):
            for key, nested_value in value.items():
                nested_prefix = f"{prefix}.{key}" if prefix else str(key)
                yield from self._iter_debug_items(nested_prefix, nested_value)
            return

        if isinstance(value, np.ndarray):
            yield prefix, value.shape, str(value.dtype)
            return

        if np.isscalar(value):
            yield prefix, (), np.asarray(value).dtype.name
            return

        yield prefix, None, type(value).__name__

    def _debug_dump_observation(self, observation: dict) -> None:
        """打印observation的结构、shape和dtype。"""
        self._print_and_log("[debug] observation dump:", level=logging.DEBUG)
        for key, shape, dtype in self._iter_debug_items("", observation):
            self._print_and_log(f"  - {key}: shape={shape}, dtype={dtype}", level=logging.DEBUG)

    def _debug_dump_result(self, result: dict) -> None:
        """打印result的结构、shape和前两帧动作。"""
        self._print_and_log("[debug] result dump:", level=logging.DEBUG)
        for key, shape, dtype in self._iter_debug_items("", result):
            self._print_and_log(f"  - {key}: shape={shape}, dtype={dtype}", level=logging.DEBUG)

        if "actions" not in result:
            self._print_and_log("  - actions: missing", level=logging.WARNING)
            return

        action_chunk = np.asarray(result["actions"])
        preview_rows = min(2, action_chunk.shape[0]) if action_chunk.ndim >= 1 else 0
        self._print_and_log(f"  - actions[:{preview_rows}] :", level=logging.DEBUG)
        if preview_rows == 0:
            self._print_and_log("[]", level=logging.DEBUG)
        else:
            self._print_and_log(str(action_chunk[:preview_rows]), level=logging.DEBUG)

    def wait_until_ready(self) -> None:
        """等待系统准备就绪：策略服务器、摄像头和机器人状态"""
        try:
            self._print_and_log("等待策略服务器元数据...")
            metadata = self.policy_client.get_server_metadata()
            self._print_and_log(f"策略服务器元数据: {metadata}")

            self._print_and_log("等待四个摄像头帧...")
            while True:
                frames = self.camera_streamer.get_frames()
                if frames is not None and all(frame is not None for frame in frames):
                    break
                time.sleep(0.05)
            self.logger.info("四个摄像头帧已就绪")

            # 检查机器人初始状态
            if self.controller is not None:
                self._print_and_log("检查初始机器人状态...")
                state = self.controller.get_current_joints()
                if state is None or state.shape != (14,):
                    raise ValueError(f"期望初始状态形状(14,)，实际得到{None if state is None else state.shape}")
                self.logger.info("机器人初始状态通过检查: shape=%s dtype=%s", state.shape, state.dtype)
        except Exception:
            self._log_exception("wait_until_ready 阶段失败")
            raise

    def _get_current_observation(self) -> dict:
        """获取当前观察数据
        
        Returns:
            包含当前状态和图像的观察字典
            
        Raises:
            RuntimeError: 当摄像头帧不完整时
        """
        # 获取摄像头帧
        frames = self.camera_streamer.get_frames()
        if frames is None or any(frame is None for frame in frames):
            self.logger.error("获取观测失败: 四个摄像头帧未就绪")
            raise RuntimeError("四个摄像头帧未就绪")

        # 获取机器人状态（如果是干跑模式则用零向量）
        if self.controller is None:
            state = np.zeros((14,), dtype=np.float32)
        else:
            state = self.controller.get_current_joints()
            if state is None:
                self.logger.error("获取观测失败: 当前机器人状态为空")
                raise RuntimeError("当前机器人状态为空")

        # 解包摄像头帧
        top_bgr, left_bgr, right_bgr, bottom_bgr = frames
        self.logger.debug(
            "观测采集成功: state_shape=%s top_shape=%s left_shape=%s right_shape=%s bottom_shape=%s",
            state.shape,
            getattr(top_bgr, "shape", None),
            getattr(left_bgr, "shape", None),
            getattr(right_bgr, "shape", None),
            getattr(bottom_bgr, "shape", None),
        )
        # 构建观察字典
        return build_observation(
            state=state,
            top_bgr=top_bgr,
            left_bgr=left_bgr,
            right_bgr=right_bgr,
            bottom_bgr=bottom_bgr,
            prompt=self.args.prompt,
            image_size=self.args.image_size,
        )

    def warmup(self) -> None:
        """预热推理：运行几次推理以加载模型和缓存"""
        for warmup_idx in range(self.args.warmup_steps):
            try:
                self._print_and_log(f"开始预热 {warmup_idx + 1}/{self.args.warmup_steps}")
                observation = self._get_current_observation()
                if self.args.debug_dump:
                    self._print_and_log(f"[debug] warmup step {warmup_idx + 1} observation", level=logging.DEBUG)
                    self._debug_dump_observation(observation)
                result = self.policy_client.infer(observation)
                if self.args.debug_dump:
                    self._print_and_log(f"[debug] warmup step {warmup_idx + 1} result", level=logging.DEBUG)
                    self._debug_dump_result(result)
                self._print_and_log(
                    f"预热 {warmup_idx + 1}/{self.args.warmup_steps}: 动作形状={np.asarray(result['actions']).shape}"
                )
            except Exception:
                self._log_exception(f"预热阶段第 {warmup_idx + 1} 次推理失败")
                raise

    def run(self) -> None:
        """主运行循环：持续获取观察、推理、执行动作"""
        step = 0
        while True:
            try:
                loop_start = time.time()  # 记录循环开始时间

                # 1. 获取当前观察
                observation = self._get_current_observation()
                if self.args.debug_dump:
                    self._debug_dump_observation(observation)

                # 2. 调用策略推理
                infer_start = time.time()
                result = self.policy_client.infer(observation)
                infer_ms = (time.time() - infer_start) * 1000.0  # 推理时间(毫秒)
                if self.args.debug_dump:
                    self._debug_dump_result(result)

                # 3. 处理推理结果
                action_chunk = np.asarray(result["actions"], dtype=np.float64)
                if action_chunk.ndim != 2 or action_chunk.shape[1] != 14:
                    raise ValueError(f"期望动作形状[T, 14]，实际得到{action_chunk.shape}")

                # 确定要执行的动作步数
                execute_steps = min(self.args.replan_steps, action_chunk.shape[0])
                execute_chunk = action_chunk[:execute_steps]  # 截取要执行的动作块

                # 4. 打印状态信息
                self._print_and_log(f"\n=== 重新规划步骤 {step} ===")
                self._print_and_log(f"推理时间: {infer_ms:.2f} ms")
                self._print_and_log(f"预测块形状: {action_chunk.shape}")
                self._print_and_log(f"执行前 {execute_steps} 个动作")
                if "policy_timing" in result:
                    self._print_and_log(f"策略计时: {result['policy_timing']}")
                if "server_timing" in result:
                    self._print_and_log(f"服务器计时: {result['server_timing']}")

                # 5. 执行动作
                if self.args.dry_run:
                    self._print_and_log("dry-run模式：跳过真实动作下发")
                else:
                    self.logger.info("步骤 %s 开始执行动作块，shape=%s", step, execute_chunk.shape)
                self.player.play(execute_chunk)
                self.logger.info("步骤 %s 动作块执行完成", step)

                # 6. 记录循环时间
                loop_ms = (time.time() - loop_start) * 1000.0
                self._print_and_log(f"循环时间: {loop_ms:.2f} ms")
                step += 1  # 步骤计数器递增
            except Exception:
                self._log_exception(f"主循环步骤 {step} 执行失败")
                raise

    def close(self) -> None:
        """关闭资源：摄像头流、机器人控制器"""
        try:
            self.camera_streamer.stop()  # 停止摄像头流
            self.logger.info("摄像头流已停止")
        except Exception:
            self.logger.exception("停止摄像头流失败")
        try:
            if self.controller is not None:
                self.controller.close()  # 关闭机器人控制器
                self.logger.info("机器人控制器已关闭")
        except Exception:
            self.logger.exception("关闭机器人控制器失败")
        self.logger.info("推理运行器关闭完成")
        self.log_listener.stop()


def main() -> None:
    """主函数：初始化运行器并启动主循环"""
    args = parse_args()  # 解析命令行参数
    runner = LocalInferenceRunner(args)  # 创建推理运行器
    try:
        runner.wait_until_ready()  # 等待系统就绪
        runner.warmup()  # 预热推理
        runner.run()  # 运行主循环
    except KeyboardInterrupt:
        runner._print_and_log("用户中断")
    except Exception:
        runner._log_exception("主流程异常退出")
        raise
    finally:
        runner.close()  # 确保资源被正确关闭


if __name__ == "__main__":
    main()