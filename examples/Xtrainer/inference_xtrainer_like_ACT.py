#!/usr/bin/env python3
"""ACT-like 风格的本地 pi0.5 推理运行器，用于 Xtrainer。

此脚本保持与 inference_xtrainer.py 相同的策略服务器、摄像头和机器人接口，
但改变了预测动作块的处理方式：

- 保持连续控制循环，而不是执行N步后重新规划
- 只要推理延迟允许，就尽可能频繁地提交新的动作块请求
- 为每个控制步骤融合重叠的动作块
- 在播放前添加一个命令级别的惯性层
- 对第一个命令动作使用更保守的启动插值
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from inference_xtrainer import DEFAULT_LOG_DIR
from inference_xtrainer import DEFAULT_PROMPT
from inference_xtrainer import LocalInferenceRunner


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="ACT-like Xtrainer 本地运行器，使用 pi0.5 策略块"
    )

    # 策略服务器参数
    parser.add_argument("--host", default="127.0.0.1", help="openpi 策略服务器主机地址")
    parser.add_argument("--port", type=int, default=8000, help="openpi 策略服务器端口")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="发送给策略的任务提示")
    parser.add_argument("--image-size", type=int, default=224, help="策略输入图像尺寸")
    parser.add_argument(
        "--single-arm-right",
        action="store_true",
        help="单右臂模式：使用7维右臂状态，锁定左臂",
    )
    parser.add_argument(
        "--raw-action-pass-through",
        action="store_true",
        help="在机器人安全检查前，以最小客户端后处理方式转发动作",
    )
    parser.add_argument("--warmup-steps", type=int, default=2, help="预热请求的数量")

    # 机器人控制参数
    parser.add_argument("--robot-host", default="127.0.0.1", help="xtrainer 机器人主机")
    parser.add_argument("--robot-port", type=int, default=6001, help="xtrainer 机器人端口")
    parser.add_argument("--control-freq", type=float, default=15.0, help="控制频率（Hz）")
    parser.add_argument("--speed-scale", type=float, default=1.0, help="机器人播放速度比例")
    parser.add_argument("--frame-sleep", type=float, default=0.0, help="每帧后的额外休眠时间")
    parser.add_argument("--action-delay", type=float, default=0.0, help="每帧播放前的延迟")
    parser.add_argument(
        "--smooth-max-step",
        type=float,
        default=0.003,
        help="稳定播放期间每个插值子步骤的最大关节增量",
    )
    parser.add_argument(
        "--smooth-min-substeps",
        type=int,
        default=6,
        help="稳定播放的最小插值子步骤数",
    )
    parser.add_argument(
        "--interp-target-hz",
        type=float,
        default=120.0,
        help="单个控制帧内的目标插值率；0表示禁用帧切片",
    )
    parser.add_argument(
        "--joint-ema-alpha",
        type=float,
        default=0.60,
        help="RobotActionPlayer内部的关节指数移动平均alpha；越低表示平滑越强",
    )
    parser.add_argument(
        "--max-joint-delta",
        type=float,
        default=0.03,
        help="每帧关节增量钳制（弧度）；0表示禁用钳制",
    )
    parser.add_argument(
        "--gripper-deadband",
        type=float,
        default=0.02,
        help="夹爪死区阈值",
    )
    parser.add_argument(
        "--gripper-alpha",
        type=float,
        default=0.40,
        help="RobotActionPlayer内部的夹爪EMA alpha",
    )
    parser.add_argument(
        "--gripper-open-threshold",
        type=float,
        default=0.30,
        help="夹爪打开阈值",
    )
    parser.add_argument(
        "--gripper-close-threshold",
        type=float,
        default=0.70,
        help="夹爪闭合阈值",
    )
    parser.add_argument(
        "--gripper-close-confirm-frames",
        type=int,
        default=3,
        help="在切换夹爪到闭合状态前需要确认的帧数",
    )
    parser.add_argument(
        "--gripper-open-confirm-frames",
        type=int,
        default=10,
        help="在切换夹爪到打开状态前需要确认的帧数",
    )
    parser.add_argument(
        "--verbose-action-log",
        action="store_true",
        help="打印每帧动作日志",
    )

    # ACT-like 特定参数
    parser.add_argument(
        "--temporal-agg",
        dest="temporal_agg",
        action="store_true",
        default=True,
        help="启用ACT-like的时间聚合（对重叠块）",
    )
    parser.add_argument(
        "--no-temporal-agg",
        dest="temporal_agg",
        action="store_false",
        help="禁用ACT-like的时间聚合",
    )
    parser.add_argument(
        "--temporal-agg-decay",
        type=float,
        default=0.08,
        help="用于时间聚合权重的指数衰减率",
    )
    parser.add_argument(
        "--command-alpha",
        type=float,
        default=0.35,
        help="新融合命令与先前融合命令的混合比例",
    )
    parser.add_argument(
        "--submit-every-steps",
        type=int,
        default=1,
        help="两个新策略请求之间最小执行的控制步骤数",
    )
    parser.add_argument(
        "--prefetch-lead-steps",
        type=int,
        default=12,
        help="当最新块剩余步骤数等于或少于此时，提交新请求",
    )
    parser.add_argument(
        "--startup-max-step",
        type=float,
        default=0.002,
        help="第一个执行动作的最大插步步长",
    )
    parser.add_argument(
        "--startup-min-substeps",
        type=int,
        default=14,
        help="第一个执行动作的最小插值子步骤数",
    )

    # 日志和显示参数
    parser.add_argument(
        "--status-every-steps",
        type=int,
        default=20,
        help="每N个执行控制步骤打印一行状态信息",
    )
    parser.add_argument("--skip-init", action="store_true", help="跳过移动到初始姿势")
    parser.add_argument("--dry-run", action="store_true", help="不控制机器人，仅运行推理")
    parser.add_argument(
        "--log-dir",
        default=str(Path(DEFAULT_LOG_DIR) / "act_like"),
        help="日志目录",
    )
    parser.add_argument(
        "--debug-dump",
        action="store_true",
        help="打印观察和结果形状，以及前几个动作行",
    )
    parser.add_argument("--show-img", action="store_true", help="显示摄像头马赛克窗口")
    parser.add_argument("--display-width", type=int, default=640, help="单面板显示宽度")
    parser.add_argument("--display-height", type=int, default=480, help="单面板显示高度")
    
    return parser.parse_args()


class ActLikeLocalInferenceRunner(LocalInferenceRunner):
    """ACT-like风格的本地推理运行器"""
    
    def __init__(self, args: argparse.Namespace):
        """初始化ACT-like运行器"""
        super().__init__(args)
        # 请求ID计数器
        self._next_request_id = 0
        # 当前待处理的请求ID
        self._pending_request_id: int | None = None
        # 上一次提交请求的步骤
        self._last_submit_step = -10**9
        # 上一次融合的动作
        self._last_fused_action: np.ndarray | None = None
        # 启动阶段是否完成
        self._startup_done = False
        # 最新推理耗时（毫秒）
        self._latest_infer_ms: float | None = None

    def _consume_ready_predictions(self) -> int:
        """消费已完成的推理结果
        
        返回:
            注册的预测结果数量
        """
        registered_count = 0
        # 从推理结果缓冲区中获取所有可用结果
        self._drain_inference_results()

        # 按request_id排序处理所有结果
        for request_id in sorted(list(self._inference_result_buffer)):
            if request_id not in self._request_start_steps:
                continue

            # 获取推理结果和耗时
            result, infer_ms = self._inference_result_buffer.pop(request_id)
            # 注册预测结果
            self._register_prediction(request_id, result)
            # 添加到就绪结果缓冲区
            self._ready_registered_results[request_id] = (result, infer_ms)
            self._latest_infer_ms = infer_ms
            
            # 如果这是当前待处理的请求，标记为完成
            if request_id == self._pending_request_id:
                self._pending_request_id = None
            registered_count += 1

        return registered_count

    def _newest_chunk_remaining_steps(self) -> int:
        """计算最新动作块剩余的步骤数
        
        返回:
            剩余步骤数，如果没有动作块则返回0
        """
        if not self._chunk_predictions:
            return 0

        newest = self._chunk_predictions[-1]
        start_step = int(newest["start_step"])
        actions = np.asarray(newest["actions"], dtype=np.float64)
        # 计算当前步骤相对于动作块开始的偏移
        offset = max(self._global_action_step - start_step, 0)
        # 返回剩余步骤数
        return max(actions.shape[0] - offset, 0)

    def _maybe_submit_streaming_request(self, *, force: bool = False) -> None:
        """可能提交一个新的流式推理请求
        
        参数:
            force: 是否强制提交请求
        """
        # 如果已有待处理请求，不提交新请求
        if self._pending_request_id is not None:
            return

        # 如果不强制提交，检查是否满足提交条件
        if not force:
            # 检查是否达到最小提交间隔
            if self._global_action_step - self._last_submit_step < max(self.args.submit_every_steps, 1):
                return
            # 检查最新块剩余步骤是否大于预取前导步骤
            if self._chunk_predictions and self._newest_chunk_remaining_steps() > self.args.prefetch_lead_steps:
                return

        # 获取当前观察
        observation = self._get_current_observation()
        if self.args.debug_dump:
            self._print_and_log(
                f"[debug] streaming request {self._next_request_id} observation",
                level=10,
            )
            self._debug_dump_observation(observation)

        # 分配新请求ID
        request_id = self._next_request_id
        self._next_request_id += 1
        # 提交推理请求
        self._submit_inference_request(request_id, observation, self._global_action_step)
        self._pending_request_id = request_id
        self._last_submit_step = self._global_action_step

    def _select_fallback_action(self) -> np.ndarray:
        """选择备用动作（当没有有效的时间聚合动作时使用）
        
        返回:
            备用动作数组
        """
        covering_actions: list[tuple[int, np.ndarray]] = []
        
        # 收集所有覆盖当前步骤的预测动作
        for prediction in self._chunk_predictions:
            start_step = int(prediction["start_step"])
            actions = np.asarray(prediction["actions"], dtype=np.float64)
            offset = self._global_action_step - start_step
            # 如果当前步骤在动作块范围内
            if 0 <= offset < actions.shape[0]:
                covering_actions.append((start_step, actions[offset]))

        # 优先使用最近开始的预测动作
        if covering_actions:
            covering_actions.sort(key=lambda item: item[0])
            return covering_actions[-1][1].astype(np.float64)

        # 如果没有覆盖当前步骤的动作，使用最新动作块中的最后一个动作
        if self._chunk_predictions:
            newest = self._chunk_predictions[-1]
            actions = np.asarray(newest["actions"], dtype=np.float64)
            start_step = int(newest["start_step"])
            # 计算偏移，确保不超出范围
            offset = int(np.clip(self._global_action_step - start_step, 0, actions.shape[0] - 1))
            return actions[offset].astype(np.float64)

        # 如果之前有融合动作，使用它
        if self._last_fused_action is not None:
            return self._last_fused_action.copy()

        # 如果控制器存在，使用当前关节状态
        if self.controller is not None:
            current_state = np.asarray(self.controller.get_current_joints(), dtype=np.float64)
            if self._action_dim == 7:
                return current_state[7:14].copy()  # 单右臂模式
            return current_state.copy()  # 双臂模式

        # 默认返回零动作
        return np.zeros((self._action_dim,), dtype=np.float64)

    def _apply_command_inertia(self, action: np.ndarray) -> np.ndarray:
        """应用命令惯性（平滑混合新动作和旧动作）
        
        参数:
            action: 新动作
            
        返回:
            平滑混合后的动作
        """
        action = np.asarray(action, dtype=np.float64)
        if self._last_fused_action is None:
            return action.copy()

        # 计算混合系数
        alpha = float(np.clip(self.args.command_alpha, 0.0, 1.0))
        # 线性混合
        blended = alpha * action + (1.0 - alpha) * self._last_fused_action

        # 保持夹爪命令不变（不进行平滑）
        if self._action_dim == 7:
            blended[6] = action[6]  # 单右臂的夹爪
        else:
            blended[6] = action[6]  # 左臂夹爪
            blended[13] = action[13]  # 右臂夹爪

        return blended.astype(np.float64)

    def _sleep_one_control_period(self) -> None:
        """休眠一个控制周期"""
        if self.args.control_freq > 0:
            time.sleep(1.0 / self.args.control_freq)

    def _execute_command(self, action: np.ndarray, *, startup: bool = False) -> None:
        """执行命令动作
        
        参数:
            action: 要执行的动作
            startup: 是否为启动阶段
        """
        # 扩展动作以供播放
        play_action = self._expand_action_for_playback(action)

        if startup:
            # 启动阶段的特殊处理
            processed_action = self.player._apply_action_postprocess(play_action)
            if self.args.dry_run or self.controller is None:
                # 如果是空运行或没有控制器，只更新记录的动作
                self.player._last_commanded_action = processed_action.copy()
                self._sleep_one_control_period()
                return

            # 计算帧时间预算
            frame_budget_s = 1.0 / self.args.control_freq if self.args.control_freq > 0 else None
            # 执行启动动作
            success = self.controller.execute_action_smooth(
                processed_action,
                max_step=self.args.startup_max_step,  # 启动阶段使用更小的步长
                min_substeps=self.args.startup_min_substeps,  # 启动阶段使用更多子步骤
                frame_budget_s=frame_budget_s if self.args.interp_target_hz > 0 else None,
                interp_target_hz=self.args.interp_target_hz,
                check_safety=True,
            )
            if not success:
                self._print_and_log("启动动作因安全检查跳过")
            self.player._last_commanded_action = processed_action.copy()
            return

        # 非启动阶段的正常执行
        if self.args.dry_run or self.controller is None:
            processed_action = self.player._apply_action_postprocess(play_action)
            self.player._last_commanded_action = processed_action.copy()
            self._sleep_one_control_period()
            return

        # 播放动作
        self.player.play(play_action[None, :])

    def run(self) -> None:
        """主运行循环"""
        step = 0
        self._print_and_log(
            "ACT-like 循环启用: submit_every_steps=%s prefetch_lead_steps=%s "
            "command_alpha=%.3f temporal_agg=%s decay=%.4f",
            self.args.submit_every_steps,
            self.args.prefetch_lead_steps,
            self.args.command_alpha,
            self.args.temporal_agg,
            self.args.temporal_agg_decay,
        )
        
        # 强制提交第一个请求
        self._maybe_submit_streaming_request(force=True)

        # 主循环
        while not self._stop_event.is_set():
            loop_start = time.time()
            try:
                # 检查工作线程状态
                self._check_worker_state()
                # 消费已完成的推理结果
                self._consume_ready_predictions()
                # 可能提交新的推理请求
                self._maybe_submit_streaming_request()

                # 如果没有可用的预测，等待
                if not self._chunk_predictions:
                    time.sleep(0.01)
                    continue

                # 选择备用动作
                fallback_action = self._select_fallback_action()
                # 计算时间聚合动作
                fused_action = self._compute_temporal_agg_action(self._global_action_step, fallback_action)
                # 应用命令惯性
                fused_action = self._apply_command_inertia(fused_action)

                # 执行命令
                self._execute_command(fused_action, startup=not self._startup_done)
                self._startup_done = True
                # 保存融合动作
                self._last_fused_action = fused_action.copy()
                # 增加全局步骤计数器
                self._global_action_step += 1
                # 清理过期的预测
                self._cleanup_predictions()
                # 再次检查是否可以提交新请求
                self._maybe_submit_streaming_request()

                # 记录性能信息
                loop_ms = (time.time() - loop_start) * 1000.0
                if step % max(self.args.status_every_steps, 1) == 0:
                    self._print_and_log(
                        "step=%s infer_ms=%s active_chunks=%s pending_request=%s loop_ms=%.2f",
                        step,
                        "n/a" if self._latest_infer_ms is None else f"{self._latest_infer_ms:.2f}",
                        len(self._chunk_predictions),
                        self._pending_request_id,
                        loop_ms,
                    )
                step += 1
            except Exception:
                self._log_exception(f"ACT-like 主循环在步骤 {step} 失败")
                raise


def main() -> None:
    """主函数"""
    args = parse_args()
    runner = ActLikeLocalInferenceRunner(args)
    try:
        # 等待直到就绪
        runner.wait_until_ready()
        # 预热
        runner.warmup()
        # 运行主循环
        runner.run()
    except KeyboardInterrupt:
        runner._print_and_log("用户中断")
    except Exception:
        runner._log_exception("ACT-like 运行器致命错误")
        raise
    finally:
        runner.close()


if __name__ == "__main__":
    main()