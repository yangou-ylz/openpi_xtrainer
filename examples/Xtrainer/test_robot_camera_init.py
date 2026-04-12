#!/usr/bin/env python3
"""Xtrainer 机械臂初始化与四摄像头实时显示测试脚本。

用途：
1. 测试机械臂控制链路是否能正常初始化。
2. 测试四个 RealSense 摄像头是否能正常初始化、持续采集并实时拼接显示。

不涉及任何策略推理、WebSocket 通信或观测上发。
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


THIS_FILE = Path(__file__).resolve()
EXAMPLES_DIR = THIS_FILE.parents[1]
REPO_ROOT = THIS_FILE.parents[2]
for path in (str(EXAMPLES_DIR), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from xtrainer import CameraStreamer
from xtrainer import XtrainerRobotController
from xtrainer import load_ini_data_camera


DEFAULT_LOG_DIR = THIS_FILE.parent / "logs"
WINDOW_NAME = "xtrainer_camera_test"


def setup_async_logger(log_dir: Path) -> tuple[logging.Logger, QueueListener, Path]:
    """配置异步文件日志。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"test_robot_camera_init_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logger = logging.getLogger("test_robot_camera_init")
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-host", default="127.0.0.1", help="xtrainer机器人控制主机")
    parser.add_argument("--robot-port", type=int, default=6001, help="xtrainer机器人控制端口")
    parser.add_argument("--control-freq", type=float, default=15.0, help="控制频率(Hz)")
    parser.add_argument("--frame-sleep", type=float, default=0.0, help="机械臂动作额外休眠时间")
    parser.add_argument("--skip-init", action="store_true", help="跳过机械臂移动到初始姿态")
    parser.add_argument("--camera-wait-timeout", type=float, default=15.0, help="等待四个摄像头首帧就绪的超时时间(秒)")
    parser.add_argument("--display-width", type=int, default=640, help="单路显示宽度")
    parser.add_argument("--display-height", type=int, default=480, help="单路显示高度")
    parser.add_argument("--log-every", type=float, default=2.0, help="每隔多少秒打印一次状态日志")
    parser.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help="运行日志目录，默认写到examples/Xtrainer/logs",
    )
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


def build_canvas(
    top_bgr: np.ndarray,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    bottom_bgr: np.ndarray,
    width: int,
    height: int,
    fps: float,
) -> np.ndarray:
    panels = [
        annotate_frame(resize_frame(top_bgr, width, height), "top"),
        annotate_frame(resize_frame(left_bgr, width, height), "left_wrist"),
        annotate_frame(resize_frame(right_bgr, width, height), "right_wrist"),
        annotate_frame(resize_frame(bottom_bgr, width, height), "bottom"),
    ]
    canvas = np.hstack(panels)
    cv2.rectangle(canvas, (0, height - 44), (330, height), (30, 30, 30), thickness=-1)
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


class RobotCameraInitTester:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.logger, self.log_listener, self.log_path = setup_async_logger(Path(args.log_dir))
        self.controller: XtrainerRobotController | None = None
        self.camera_streamer: CameraStreamer | None = None
        self._last_log_time = 0.0

    def _print_and_log(self, message: str, *args: object, level: int = logging.INFO) -> None:
        text = message % args if args else message
        print(text)
        self.logger.log(level, message, *args)

    def _log_exception(self, message: str, *args: object) -> None:
        text = message % args if args else message
        print(text)
        self.logger.exception(message, *args)

    def initialize_robot(self) -> None:
        self._print_and_log(f"日志文件: {self.log_path}")
        self._print_and_log("初始化机械臂控制器...")
        self.controller = XtrainerRobotController(
            control_freq=self.args.control_freq,
            robot_host=self.args.robot_host,
            robot_port=self.args.robot_port,
            frame_sleep=self.args.frame_sleep,
        )
        joints = self.controller.get_current_joints()
        self._print_and_log(
            "机械臂初始化成功: joints_shape=%s dtype=%s",
            getattr(joints, "shape", None),
            getattr(joints, "dtype", None),
        )
        if not self.args.skip_init:
            self._print_and_log("移动到初始姿态...")
            self.controller.move_to_init_pose()
            init_joints = self.controller.get_current_joints()
            self._print_and_log(
                "机械臂初始姿态到位: joints_shape=%s dtype=%s",
                getattr(init_joints, "shape", None),
                getattr(init_joints, "dtype", None),
            )
        else:
            self._print_and_log("已跳过机械臂初始位姿动作")

    def initialize_cameras(self) -> None:
        self._print_and_log("加载摄像头配置并启动四路视频流...")
        camera_cfg = load_ini_data_camera()
        self._print_and_log("当前摄像头配置键: %s", sorted(camera_cfg.keys()))
        self.camera_streamer = CameraStreamer(camera_cfg)
        self.camera_streamer.start()

        start_time = time.time()
        while True:
            frames = self.camera_streamer.get_frames()
            if frames is not None and all(frame is not None for frame in frames):
                top_bgr, left_bgr, right_bgr, bottom_bgr = frames
                self._print_and_log(
                    "四个摄像头首帧已就绪: top=%s left=%s right=%s bottom=%s",
                    getattr(top_bgr, "shape", None),
                    getattr(left_bgr, "shape", None),
                    getattr(right_bgr, "shape", None),
                    getattr(bottom_bgr, "shape", None),
                )
                return
            if time.time() - start_time > self.args.camera_wait_timeout:
                raise TimeoutError(
                    f"等待四个摄像头首帧超时，超过 {self.args.camera_wait_timeout:.1f} 秒"
                )
            time.sleep(0.05)

    def run_display_loop(self) -> None:
        if self.camera_streamer is None:
            raise RuntimeError("摄像头流尚未初始化")

        self._print_and_log("开始实时拼接显示四路视频流，按 q 退出")
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        prev_time = time.time()
        while True:
            frames = self.camera_streamer.get_frames()
            if frames is None or any(frame is None for frame in frames):
                raise RuntimeError("实时显示阶段检测到摄像头帧丢失")

            top_bgr, left_bgr, right_bgr, bottom_bgr = frames
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            canvas = build_canvas(
                top_bgr=top_bgr,
                left_bgr=left_bgr,
                right_bgr=right_bgr,
                bottom_bgr=bottom_bgr,
                width=self.args.display_width,
                height=self.args.display_height,
                fps=fps,
            )
            cv2.imshow(WINDOW_NAME, canvas)

            if now - self._last_log_time >= self.args.log_every:
                state = None
                if self.controller is not None:
                    state = self.controller.get_current_joints()
                self._print_and_log(
                    "运行中: fps=%.2f top=%s left=%s right=%s bottom=%s robot_state_shape=%s",
                    fps,
                    getattr(top_bgr, "shape", None),
                    getattr(left_bgr, "shape", None),
                    getattr(right_bgr, "shape", None),
                    getattr(bottom_bgr, "shape", None),
                    getattr(state, "shape", None),
                )
                self._last_log_time = now

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                self._print_and_log("收到退出指令，结束测试")
                break

    def close(self) -> None:
        try:
            cv2.destroyAllWindows()
        except Exception:
            self.logger.exception("关闭OpenCV窗口失败")
        try:
            if self.camera_streamer is not None:
                self.camera_streamer.stop()
                self.logger.info("摄像头流已停止")
        except Exception:
            self.logger.exception("停止摄像头流失败")
        try:
            if self.controller is not None:
                self.controller.close()
                self.logger.info("机器人控制器已关闭")
        except Exception:
            self.logger.exception("关闭机器人控制器失败")
        self.logger.info("测试脚本关闭完成")
        self.log_listener.stop()


def main() -> None:
    args = parse_args()
    tester = RobotCameraInitTester(args)
    try:
        tester.initialize_robot()
        tester.initialize_cameras()
        tester.run_display_loop()
    except KeyboardInterrupt:
        tester._print_and_log("用户中断")
    except Exception:
        tester._log_exception("测试流程异常退出")
        raise
    finally:
        tester.close()


if __name__ == "__main__":
    main()