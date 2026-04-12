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
import threading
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
WINDOW_NAME = "xtrainer_inference_stream"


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
    parser.add_argument("--single-arm-right", action="store_true", help="启用右臂单臂模式：输入右臂7维+三摄像头，左臂保持锁定")
    parser.add_argument("--raw-action-pass-through", action="store_true", help="尽量少处理动作并直接转发到底层控制器（仍保留底层安全检查）")
    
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
    parser.add_argument("--speed-scale", type=float, default=1.0, help="动作回放速度缩放因子，值越大越快")
    parser.add_argument("--frame-sleep", type=float, default=0.0, help="每帧动作执行后的额外休眠时间")
    parser.add_argument("--action-delay", type=float, default=0.0, help="每帧动作执行前的延迟时间")
    parser.add_argument("--smooth-max-step", type=float, default=0.005, help="平滑执行时每个插值子步允许的最大关节变化(rad)")
    parser.add_argument("--smooth-min-substeps", type=int, default=2, help="平滑执行时每个动作至少拆分成多少个子步")
    parser.add_argument("--interp-target-hz", type=float, default=0.0, help="单个控制周期内部的目标插值频率(Hz)；默认0表示关闭帧内定时切片")
    parser.add_argument("--joint-ema-alpha", type=float, default=1.0, help="关节动作指数平滑系数，默认1表示关闭EMA")
    parser.add_argument("--max-joint-delta", type=float, default=0.0, help="单次控制周期内每个关节允许的最大变化(rad)；默认0表示关闭限幅")
    parser.add_argument("--gripper-deadband", type=float, default=0.0, help="夹爪死区阈值，默认0表示关闭")
    parser.add_argument("--gripper-alpha", type=float, default=1.0, help="夹爪动作指数平滑系数，默认1表示关闭额外平滑")
    parser.add_argument("--gripper-open-threshold", type=float, default=0.30, help="夹爪判定为打开的阈值")
    parser.add_argument("--gripper-close-threshold", type=float, default=0.70, help="夹爪判定为闭合的阈值")
    parser.add_argument("--gripper-close-confirm-frames", type=int, default=2, help="夹爪切换到闭合状态前需要连续确认的帧数")
    parser.add_argument("--gripper-open-confirm-frames", type=int, default=8, help="夹爪切换到打开状态前需要连续确认的帧数")
    parser.add_argument("--verbose-action-log", action="store_true", help="打印高频逐帧动作日志，默认关闭以减少控制抖动")
    parser.add_argument("--temporal-agg", dest="temporal_agg", action="store_true", default=True, help="启用ACT风格的temporal aggregation动作融合")
    parser.add_argument("--no-temporal-agg", dest="temporal_agg", action="store_false", help="关闭ACT风格的temporal aggregation动作融合")
    parser.add_argument("--temporal-agg-decay", type=float, default=0.01, help="ACT风格temporal aggregation的指数衰减系数")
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
    parser.add_argument("--show-img", action="store_true", help="实时拼接显示四路摄像头画面")
    parser.add_argument("--display-width", type=int, default=640, help="单路显示宽度")
    parser.add_argument("--display-height", type=int, default=480, help="单路显示高度")
    return parser.parse_args()


def resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def annotate_frame(frame: np.ndarray, name: str) -> np.ndarray:
    annotated = frame.copy()
    cv2.rectangle(annotated, (0, 0), (250, 40), (30, 30, 30), thickness=-1)
    cv2.putText(
        annotated,
        name,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def build_display_canvas(
    top_bgr: np.ndarray,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    bottom_bgr: np.ndarray,
    width: int,
    height: int,
    fps: float,
    single_arm_right: bool = False,
) -> np.ndarray:
    if single_arm_right:
        panels = [
            annotate_frame(resize_frame(top_bgr, width, height), "top"),
            annotate_frame(resize_frame(right_bgr, width, height), "right_wrist"),
            annotate_frame(resize_frame(bottom_bgr, width, height), "bottom"),
        ]
    else:
        panels = [
            annotate_frame(resize_frame(top_bgr, width, height), "top"),
            annotate_frame(resize_frame(left_bgr, width, height), "left_wrist"),
            annotate_frame(resize_frame(right_bgr, width, height), "right_wrist"),
            annotate_frame(resize_frame(bottom_bgr, width, height), "bottom"),
        ]
    canvas = np.hstack(panels)
    cv2.rectangle(canvas, (0, height - 44), (360, height), (30, 30, 30), thickness=-1)
    cv2.putText(
        canvas,
        f"display_fps: {fps:.2f} | press q to quit",
        (12, height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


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
    single_arm_right: bool = False,
) -> dict:
    """构建策略观察数据字典
    
    Args:
        state: 机器人关节状态，双臂模式为(14,)，右臂单臂模式为(7,)
        top_bgr: 顶部摄像头BGR图像
        left_bgr: 左腕摄像头BGR图像
        right_bgr: 右腕摄像头BGR图像
        bottom_bgr: 底部摄像头BGR图像
        prompt: 任务提示词
        image_size: 图像目标尺寸
        
    Returns:
        包含状态、图像和提示词的观察字典
    """
    if single_arm_right:
        if state.shape != (7,):
            raise ValueError(f"单臂模式期望状态形状(7,)，实际得到{state.shape}")
        return {
            "state": state.astype(np.float32),
            "images": {
                "cam_high": bgr_to_policy_image(top_bgr, image_size),
                "cam_low": bgr_to_policy_image(bottom_bgr, image_size),
                "cam_right_wrist": bgr_to_policy_image(right_bgr, image_size),
            },
            "prompt": prompt,
        }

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
        self._last_display_time = time.time()
        self._stop_event = threading.Event()
        self._display_thread: threading.Thread | None = None
        self._inference_thread: threading.Thread | None = None
        self._inference_requests: queue.Queue[tuple[int, dict]] = queue.Queue(maxsize=1)
        self._inference_results: queue.Queue[tuple[int, dict, float]] = queue.Queue(maxsize=1)
        self._inference_result_buffer: dict[int, tuple[dict, float]] = {}
        self._registered_predictions: dict[int, dict[str, object]] = {}
        self._ready_registered_results: dict[int, tuple[dict, float]] = {}
        self._request_start_steps: dict[int, int] = {}
        self._chunk_predictions: list[dict[str, object]] = []
        self._global_action_step = 0
        self._worker_exception: BaseException | None = None
        self._action_dim = 7 if args.single_arm_right else 14
        self._left_lock_state: np.ndarray | None = None
        self._print_and_log(f"日志文件: {self.log_path}")
        self.logger.info(
            "运行参数: host=%s port=%s robot_host=%s robot_port=%s control_freq=%.3f dry_run=%s single_arm_right=%s raw_action_pass_through=%s replan_steps=%s warmup_steps=%s image_size=%s debug_dump=%s show_img=%s smooth_max_step=%.4f smooth_min_substeps=%s interp_target_hz=%.1f joint_ema_alpha=%.3f max_joint_delta=%.4f gripper_deadband=%.4f gripper_alpha=%.3f gripper_open_threshold=%.3f gripper_close_threshold=%.3f gripper_close_confirm_frames=%s gripper_open_confirm_frames=%s verbose_action_log=%s temporal_agg=%s temporal_agg_decay=%.4f",
            args.host,
            args.port,
            args.robot_host,
            args.robot_port,
            args.control_freq,
            args.dry_run,
            args.single_arm_right,
            args.raw_action_pass_through,
            args.replan_steps,
            args.warmup_steps,
            args.image_size,
            args.debug_dump,
            args.show_img,
            args.smooth_max_step,
            args.smooth_min_substeps,
            args.interp_target_hz,
            args.joint_ema_alpha,
            args.max_joint_delta,
            args.gripper_deadband,
            args.gripper_alpha,
            args.gripper_open_threshold,
            args.gripper_close_threshold,
            args.gripper_close_confirm_frames,
            args.gripper_open_confirm_frames,
            args.verbose_action_log,
            args.temporal_agg,
            args.temporal_agg_decay,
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
            smooth_execute=not args.raw_action_pass_through,
            smooth_max_step=args.smooth_max_step,
            smooth_min_substeps=args.smooth_min_substeps,
            interp_target_hz=args.interp_target_hz,
            joint_ema_alpha=args.joint_ema_alpha,
            max_joint_delta=args.max_joint_delta,
            gripper_deadband=args.gripper_deadband,
            gripper_alpha=args.gripper_alpha,
            gripper_open_threshold=args.gripper_open_threshold,
            gripper_close_threshold=args.gripper_close_threshold,
            gripper_close_confirm_frames=args.gripper_close_confirm_frames,
            gripper_open_confirm_frames=args.gripper_open_confirm_frames,
            verbose_action_log=args.verbose_action_log,
            skip_init=args.skip_init,
            dry_run=args.dry_run,
            raw_action_pass_through=args.raw_action_pass_through,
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
        if self.args.show_img:
            self._display_thread = threading.Thread(
                target=self._display_loop,
                name="display-thread",
                daemon=True,
            )
            self._display_thread.start()
            self.logger.info("显示线程已启动")

        # 创建WebSocket策略客户端
        self._print_and_log(f"连接策略客户端: {args.host}:{args.port}")
        self.policy_client = websocket_client_policy.WebsocketClientPolicy(
            host=args.host,
            port=args.port,
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="policy-prefetch-thread",
            daemon=True,
        )
        self._inference_thread.start()
        self.logger.info("异步推理线程已启动")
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

    def _display_loop(self) -> None:
        """独立线程中实时拼接显示四路摄像头视频流。"""
        try:
            while not self._stop_event.is_set():
                frames = self.camera_streamer.get_frames()
                if frames is None or any(frame is None for frame in frames):
                    time.sleep(0.01)
                    continue

                top_bgr, left_bgr, right_bgr, bottom_bgr = frames
                now = time.time()
                fps = 1.0 / max(now - self._last_display_time, 1e-6)
                self._last_display_time = now
                canvas = build_display_canvas(
                    top_bgr=top_bgr,
                    left_bgr=left_bgr,
                    right_bgr=right_bgr,
                    bottom_bgr=bottom_bgr,
                    width=self.args.display_width,
                    height=self.args.display_height,
                    fps=fps,
                    single_arm_right=self.args.single_arm_right,
                )
                cv2.imshow(WINDOW_NAME, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    self._print_and_log("显示线程收到退出指令", level=logging.INFO)
                    self._stop_event.set()
                    break
        except Exception as exc:
            self._worker_exception = exc
            self._stop_event.set()

    def _inference_loop(self) -> None:
        """后台线程：串行执行策略推理请求，并把结果放回结果队列。"""
        try:
            while not self._stop_event.is_set():
                try:
                    request_id, observation = self._inference_requests.get(timeout=0.1)
                except queue.Empty:
                    continue

                infer_start = time.time()
                result = self.policy_client.infer(observation)
                infer_ms = (time.time() - infer_start) * 1000.0
                self._inference_results.put((request_id, result, infer_ms))
        except Exception as exc:
            self._worker_exception = exc
            self._stop_event.set()

    def _drain_inference_results(self) -> None:
        while True:
            try:
                result_id, result, infer_ms = self._inference_results.get_nowait()
            except queue.Empty:
                break
            self._inference_result_buffer[result_id] = (result, infer_ms)

    def _submit_inference_request(self, request_id: int, observation: dict, start_step: int) -> None:
        self._check_worker_state()
        self._request_start_steps[request_id] = start_step
        self._inference_requests.put((request_id, observation))
        self.logger.debug("已提交异步推理请求: request_id=%s start_step=%s", request_id, start_step)

    def _await_inference_result(self, request_id: int) -> tuple[dict, float]:
        while not self._stop_event.is_set():
            self._check_worker_state()
            if request_id in self._ready_registered_results:
                return self._ready_registered_results.pop(request_id)
            self._drain_inference_results()
            if request_id in self._inference_result_buffer:
                return self._inference_result_buffer.pop(request_id)
            time.sleep(0.01)

        self._check_worker_state()
        raise KeyboardInterrupt

    def _check_worker_state(self) -> None:
        if self._worker_exception is not None:
            raise RuntimeError("后台线程异常退出") from self._worker_exception

    def _register_prediction(self, request_id: int, result: dict) -> dict[str, object]:
        if request_id in self._registered_predictions:
            return self._registered_predictions[request_id]

        if request_id not in self._request_start_steps:
            raise KeyError(f"未找到 request_id={request_id} 对应的 start_step")

        action_chunk = np.asarray(result["actions"], dtype=np.float64)
        if action_chunk.ndim != 2 or action_chunk.shape[1] != self._action_dim:
            raise ValueError(f"期望动作形状[T, {self._action_dim}]，实际得到{action_chunk.shape}")

        prediction = {
            "request_id": request_id,
            "start_step": self._request_start_steps.pop(request_id),
            "actions": action_chunk,
        }
        self._chunk_predictions.append(prediction)
        self._chunk_predictions.sort(key=lambda item: int(item["start_step"]))
        self._registered_predictions[request_id] = prediction
        return prediction

    def _cleanup_predictions(self) -> None:
        self._chunk_predictions = [
            prediction
            for prediction in self._chunk_predictions
            if int(prediction["start_step"]) + int(np.asarray(prediction["actions"]).shape[0]) > self._global_action_step
        ]
        active_request_ids = {int(prediction["request_id"]) for prediction in self._chunk_predictions}
        self._registered_predictions = {
            request_id: prediction
            for request_id, prediction in self._registered_predictions.items()
            if request_id in active_request_ids
        }

    def _compute_temporal_agg_action(self, step_index: int, fallback_action: np.ndarray) -> np.ndarray:
        candidates: list[tuple[int, np.ndarray]] = []
        for prediction in self._chunk_predictions:
            start_step = int(prediction["start_step"])
            actions = np.asarray(prediction["actions"], dtype=np.float64)
            offset = step_index - start_step
            if 0 <= offset < actions.shape[0]:
                candidates.append((start_step, actions[offset]))

        if not candidates:
            return fallback_action

        candidates.sort(key=lambda item: item[0])
        if not self.args.temporal_agg or len(candidates) == 1:
            return candidates[-1][1]

        actions_for_step = np.stack([action for _, action in candidates], axis=0)
        exp_weights = np.exp(-self.args.temporal_agg_decay * np.arange(len(actions_for_step), dtype=np.float64))
        exp_weights = exp_weights / exp_weights.sum()
        fused_action = (actions_for_step * exp_weights[:, None]).sum(axis=0)
        # Grippers behave more like latch commands than arm joints; using the newest value
        # avoids open/close oscillation caused by averaging different prediction chunks.
        if self._action_dim == 7:
            fused_action[6] = actions_for_step[-1, 6]
        else:
            fused_action[6] = actions_for_step[-1, 6]
            fused_action[13] = actions_for_step[-1, 13]
        return fused_action.astype(np.float64)

    def _expand_action_for_playback(self, action: np.ndarray) -> np.ndarray:
        if self._action_dim != 7:
            return np.asarray(action, dtype=np.float64)

        right_action = np.asarray(action, dtype=np.float64)
        if right_action.shape != (7,):
            raise ValueError(f"单臂模式期望动作形状(7,)，实际得到{right_action.shape}")

        if self._left_lock_state is None:
            if self.controller is None:
                self._left_lock_state = np.zeros((7,), dtype=np.float64)
            else:
                current = self.controller.get_current_joints()
                self._left_lock_state = np.asarray(current, dtype=np.float64)[:7].copy()

        full_action = np.zeros((14,), dtype=np.float64)
        full_action[:7] = self._left_lock_state
        full_action[7:14] = right_action
        return full_action

    def _play_action_chunk_with_prefetch(
        self,
        execute_chunk: np.ndarray,
        next_request_id: int,
    ) -> int:
        if execute_chunk.size == 0:
            return next_request_id

        prefetch_submitted = False
        trigger_index = max(execute_chunk.shape[0] // 2, 0)

        for idx in range(execute_chunk.shape[0]):
            self._check_worker_state()
            if self._stop_event.is_set():
                raise KeyboardInterrupt

            current_step = self._global_action_step

            if (
                not prefetch_submitted
                and idx >= trigger_index
                and idx < execute_chunk.shape[0] - 1
            ):
                next_observation = self._get_current_observation()
                if self.args.debug_dump:
                    self._print_and_log(
                        f"[debug] prefetch request {next_request_id} observation",
                        level=logging.DEBUG,
                    )
                    self._debug_dump_observation(next_observation)
                self._submit_inference_request(next_request_id, next_observation, current_step)
                prefetch_submitted = True

            self._drain_inference_results()
            for buffered_request_id in list(sorted(self._inference_result_buffer)):
                if buffered_request_id in self._request_start_steps:
                    buffered_result, buffered_infer_ms = self._inference_result_buffer[buffered_request_id]
                    self._register_prediction(buffered_request_id, buffered_result)
                    self._ready_registered_results[buffered_request_id] = (
                        buffered_result,
                        buffered_infer_ms,
                    )
                    self._inference_result_buffer.pop(buffered_request_id, None)
                    self.logger.debug("已提前注册预测块: request_id=%s", buffered_request_id)

            fused_action = self._compute_temporal_agg_action(current_step, execute_chunk[idx])

            play_action = self._expand_action_for_playback(fused_action)
            self.player.play(play_action[None, :])
            self._global_action_step += 1
            self._cleanup_predictions()

        if not prefetch_submitted:
            next_observation = self._get_current_observation()
            if self.args.debug_dump:
                self._print_and_log(
                    f"[debug] prefetch request {next_request_id} observation",
                    level=logging.DEBUG,
                )
                self._debug_dump_observation(next_observation)
            self._submit_inference_request(next_request_id, next_observation, self._global_action_step)

        return next_request_id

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
            state = np.zeros((7,), dtype=np.float32) if self.args.single_arm_right else np.zeros((14,), dtype=np.float32)
        else:
            full_state = self.controller.get_current_joints()
            if full_state is None:
                self.logger.error("获取观测失败: 当前机器人状态为空")
                raise RuntimeError("当前机器人状态为空")
            full_state = np.asarray(full_state, dtype=np.float32).copy()

            if self.args.single_arm_right:
                if self._left_lock_state is None:
                    self._left_lock_state = full_state[:7].astype(np.float64).copy()
                state = full_state[7:14].copy()
            else:
                state = full_state

            # Match the old ACT script: for grippers, feed back the last commanded value
            # instead of delayed/mechanically quantized hardware feedback.
            player_last_action = self.player.get_last_commanded_action()
            if player_last_action is not None:
                if self.args.single_arm_right:
                    state[6] = float(np.clip(player_last_action[13], 0.0, 1.0))
                else:
                    state[6] = float(np.clip(player_last_action[6], 0.0, 1.0))
                    state[13] = float(np.clip(player_last_action[13], 0.0, 1.0))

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
            single_arm_right=self.args.single_arm_right,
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
                self._submit_inference_request(warmup_idx, observation, -1)
                result, _ = self._await_inference_result(warmup_idx)
                self._request_start_steps.pop(warmup_idx, None)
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
        next_request_id = 0
        observation = self._get_current_observation()
        if self.args.debug_dump:
            self._debug_dump_observation(observation)
        self._submit_inference_request(next_request_id, observation, self._global_action_step)

        while not self._stop_event.is_set():
            try:
                loop_start = time.time()  # 记录循环开始时间

                # 1. 获取当前块的推理结果
                result, infer_ms = self._await_inference_result(next_request_id)
                prediction = self._register_prediction(next_request_id, result)
                if self.args.debug_dump:
                    self._debug_dump_result(result)

                # 3. 处理推理结果
                action_chunk = np.asarray(prediction["actions"], dtype=np.float64)
                start_step = int(prediction["start_step"])
                local_offset = max(self._global_action_step - start_step, 0)
                if local_offset >= action_chunk.shape[0]:
                    self.logger.warning(
                        "预测块已过期: request_id=%s start_step=%s global_step=%s shape=%s",
                        next_request_id,
                        start_step,
                        self._global_action_step,
                        action_chunk.shape,
                    )
                    next_request_id += 1
                    observation = self._get_current_observation()
                    if self.args.debug_dump:
                        self._debug_dump_observation(observation)
                    self._submit_inference_request(next_request_id, observation, self._global_action_step)
                    continue

                # 确定要执行的动作步数
                execute_steps = min(self.args.replan_steps, action_chunk.shape[0] - local_offset)
                execute_chunk = action_chunk[local_offset : local_offset + execute_steps]

                # 4. 打印状态信息
                self._print_and_log(f"\n=== 重新规划步骤 {step} ===")
                self._print_and_log(f"推理时间: {infer_ms:.2f} ms")
                self._print_and_log(f"预测块形状: {action_chunk.shape}")
                self._print_and_log(f"执行前 {execute_steps} 个动作")
                self._print_and_log(f"temporal aggregation: {'on' if self.args.temporal_agg else 'off'}")
                if "policy_timing" in result:
                    self._print_and_log(f"策略计时: {result['policy_timing']}")
                if "server_timing" in result:
                    self._print_and_log(f"服务器计时: {result['server_timing']}")

                # 5. 执行动作
                if self.args.dry_run:
                    self._print_and_log("dry-run模式：跳过真实动作下发")
                    self._global_action_step += execute_steps
                    self._cleanup_predictions()
                    next_request_id += 1
                    observation = self._get_current_observation()
                    if self.args.debug_dump:
                        self._debug_dump_observation(observation)
                    self._submit_inference_request(next_request_id, observation, self._global_action_step)
                else:
                    self.logger.info("步骤 %s 开始执行动作块，shape=%s", step, execute_chunk.shape)
                    next_request_id += 1
                    self._play_action_chunk_with_prefetch(execute_chunk, next_request_id)
                self.logger.info("步骤 %s 动作块执行完成", step)

                # 6. 记录循环时间
                loop_ms = (time.time() - loop_start) * 1000.0
                self._print_and_log(f"循环时间: {loop_ms:.2f} ms")
                step += 1  # 步骤计数器递增
                self._check_worker_state()
            except Exception:
                self._log_exception(f"主循环步骤 {step} 执行失败")
                raise

    def close(self) -> None:
        """关闭资源：摄像头流、机器人控制器"""
        self._stop_event.set()
        try:
            if self._display_thread is not None:
                self._display_thread.join(timeout=1.0)
        except Exception:
            self.logger.exception("等待显示线程退出失败")
        try:
            if self._inference_thread is not None:
                self._inference_thread.join(timeout=1.0)
        except Exception:
            self.logger.exception("等待异步推理线程退出失败")
        try:
            cv2.destroyAllWindows()
        except Exception:
            self.logger.exception("关闭OpenCV窗口失败")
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