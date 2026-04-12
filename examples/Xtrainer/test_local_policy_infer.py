#!/usr/bin/env python3
"""本地进程内 policy 推理压测脚本。

用途：
1. 直接在本进程内加载 openpi policy
2. 不走 websocket
3. 不接真实机器人和相机
4. 持续发送伪造 observation，评估本地推理上限性能
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np


DEFAULT_PROMPT = "from snack cabinet grab red kebike into the yellow desk with right hand"
DEFAULT_CONFIG = "pi05_snack_lora_4cam"
DEFAULT_CHECKPOINT = "/home/chaijin/openpi/checkpoints/pi05_snack_lora_4cam/snack_4cam_300k/200000"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地进程内 policy 推理压测")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="训练配置名")
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT, help="checkpoint 目录")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="任务提示词")
    parser.add_argument("--image-size", type=int, default=224, help="伪造图像尺寸")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--duration-seconds", type=float, default=10.0, help="持续推理总时长")
    parser.add_argument("--sleep-seconds", type=float, default=0.0, help="每轮推理后的额外休眠")
    parser.add_argument("--progress-interval", type=float, default=1.0, help="打印进度的时间间隔")
    parser.add_argument("--device-index", type=int, default=4, help="使用的 GPU 编号")
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=1,
        help="正式统计前先执行多少次 warmup；用于吃掉 JAX 首轮编译开销",
    )
    parser.add_argument(
        "--dump-observation",
        action="store_true",
        help="打印第一帧 observation 的键名、shape、dtype",
    )
    parser.add_argument(
        "--reuse-observation",
        action="store_true",
        help="复用第一帧 observation，尽量压低客户端构造开销，测更接近本地推理上限的性能",
    )
    return parser.parse_args()


def configure_runtime(device_index: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_index)
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def make_fake_image(image_size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 256, size=(3, image_size, image_size), dtype=np.uint8)


def make_fake_observation(prompt: str, image_size: int, seed: int, step: int) -> dict:
    rng = np.random.default_rng(seed + step)
    state = np.linspace(-0.2, 0.2, 14, dtype=np.float32)
    state = state + np.float32(step * 0.001)
    return {
        "state": state,
        "images": {
            "cam_high": make_fake_image(image_size, rng),
            "cam_low": make_fake_image(image_size, rng),
            "cam_left_wrist": make_fake_image(image_size, rng),
            "cam_right_wrist": make_fake_image(image_size, rng),
        },
        "prompt": prompt,
    }


def iter_items(prefix: str, value: object):
    if isinstance(value, dict):
        for key, nested_value in value.items():
            nested_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield from iter_items(nested_prefix, nested_value)
        return

    if isinstance(value, np.ndarray):
        yield prefix, value.shape, str(value.dtype)
        return

    if np.isscalar(value):
        yield prefix, (), np.asarray(value).dtype.name
        return

    yield prefix, None, type(value).__name__


def print_observation_summary(observation: dict) -> None:
    print("observation summary:")
    for key, shape, dtype in iter_items("", observation):
        print(f"  - {key}: shape={shape}, dtype={dtype}")


def print_result_summary(result: dict) -> None:
    print("result summary:")
    for key, shape, dtype in iter_items("", result):
        print(f"  - {key}: shape={shape}, dtype={dtype}")
    actions = np.asarray(result["actions"])
    preview_rows = min(2, actions.shape[0])
    print(f"actions[:{preview_rows}]:")
    print(actions[:preview_rows])


@dataclasses.dataclass
class PerformanceStats:
    load_ms: float | None = None
    success_count: int = 0
    failure_count: int = 0
    local_infer_ms: list[float] = dataclasses.field(default_factory=list)
    policy_infer_ms: list[float] = dataclasses.field(default_factory=list)
    non_model_overhead_ms: list[float] = dataclasses.field(default_factory=list)
    action_shapes: dict[str, int] = dataclasses.field(default_factory=dict)
    error_messages: list[str] = dataclasses.field(default_factory=list)

    def record_success(self, result: dict, local_infer_ms: float) -> None:
        self.success_count += 1
        self.local_infer_ms.append(local_infer_ms)

        policy_infer_ms = None
        if "policy_timing" in result and isinstance(result["policy_timing"], dict):
            policy_infer_ms = result["policy_timing"].get("infer_ms")
            if policy_infer_ms is not None:
                self.policy_infer_ms.append(float(policy_infer_ms))
                self.non_model_overhead_ms.append(max(0.0, float(local_infer_ms) - float(policy_infer_ms)))

        actions = np.asarray(result["actions"])
        shape_key = str(tuple(actions.shape))
        self.action_shapes[shape_key] = self.action_shapes.get(shape_key, 0) + 1

    def record_failure(self, exc: Exception) -> None:
        self.failure_count += 1
        if len(self.error_messages) < 5:
            self.error_messages.append(f"{type(exc).__name__}: {exc}")

    def total_requests(self) -> int:
        return self.success_count + self.failure_count

    def _format_metric(self, values: list[float]) -> str:
        if not values:
            return "n/a"
        array = np.asarray(values, dtype=np.float64)
        return (
            f"avg={array.mean():.2f} ms, p50={np.percentile(array, 50):.2f} ms, "
            f"p95={np.percentile(array, 95):.2f} ms, max={array.max():.2f} ms"
        )

    def print_summary(self, elapsed_seconds: float) -> None:
        print("\n=== performance summary ===")
        print(f"policy load latency: {self.load_ms:.2f} ms" if self.load_ms is not None else "policy load latency: n/a")
        print(f"elapsed seconds: {elapsed_seconds:.2f}")
        print(f"total requests: {self.total_requests()}")
        print(f"success count: {self.success_count}")
        print(f"failure count: {self.failure_count}")
        if elapsed_seconds > 0:
            print(f"throughput: {self.success_count / elapsed_seconds:.2f} successful req/s")
        print(f"local policy.infer total: {self._format_metric(self.local_infer_ms)}")
        print(f"policy_timing.infer_ms: {self._format_metric(self.policy_infer_ms)}")
        print(f"non-model overhead: {self._format_metric(self.non_model_overhead_ms)}")
        print(f"action shapes: {json.dumps(self.action_shapes, ensure_ascii=False)}")
        if self.error_messages:
            print("sample errors:")
            for message in self.error_messages:
                print(f"  - {message}")


def run_single_infer(policy, observation: dict) -> tuple[dict, float]:
    infer_start = time.perf_counter()
    result = policy.infer(observation)
    local_infer_ms = (time.perf_counter() - infer_start) * 1000.0

    if "actions" not in result:
        raise ValueError("本地 policy 返回结果里没有 actions 字段")

    actions = np.asarray(result["actions"])
    if actions.ndim != 2 or actions.shape[1] != 14:
        raise ValueError(f"actions 形状异常: {actions.shape}")

    return result, local_infer_ms


def main() -> int:
    args = parse_args()
    configure_runtime(args.device_index)

    import jax

    from openpi.policies import policy_config
    from openpi.training import config as training_config

    stats = PerformanceStats()

    print(f"loading local policy on GPU {args.device_index} ...")
    print(f"JAX backend: {jax.default_backend()}")
    print(f"JAX devices: {jax.devices()}")

    load_start = time.perf_counter()
    train_cfg = training_config.get_config(args.config)
    policy = policy_config.create_trained_policy(
        train_cfg,
        args.checkpoint_dir,
        default_prompt=args.prompt,
    )
    stats.load_ms = (time.perf_counter() - load_start) * 1000.0
    print(f"policy load latency: {stats.load_ms:.2f} ms")

    first_observation = make_fake_observation(args.prompt, args.image_size, args.seed, 0)
    if args.dump_observation:
        print_observation_summary(first_observation)

    first_result: dict | None = None

    if args.warmup_requests > 0:
        print(f"running warmup requests: {args.warmup_requests}")
        for warmup_step in range(args.warmup_requests):
            observation = first_observation if args.reuse_observation else make_fake_observation(
                args.prompt, args.image_size, args.seed, warmup_step
            )
            try:
                result, local_infer_ms = run_single_infer(policy, observation)
                if first_result is None:
                    first_result = result
                policy_infer_ms = result.get("policy_timing", {}).get("infer_ms") if isinstance(result, dict) else None
                print(
                    f"warmup {warmup_step + 1}/{args.warmup_requests}: "
                    f"local_infer_ms={local_infer_ms:.2f}, policy_infer_ms={policy_infer_ms}"
                )
            except Exception as exc:
                print(f"warmup 失败: {type(exc).__name__}: {exc}")
                return 1

    start_time = time.perf_counter()
    next_progress_time = start_time + args.progress_interval
    step = 0

    while True:
        now = time.perf_counter()
        elapsed = now - start_time
        if elapsed >= args.duration_seconds:
            break

        observation = first_observation if args.reuse_observation else make_fake_observation(
            args.prompt, args.image_size, args.seed, step + args.warmup_requests
        )

        try:
            result, local_infer_ms = run_single_infer(policy, observation)

            stats.record_success(result, local_infer_ms)
            if first_result is None:
                first_result = result
        except Exception as exc:
            stats.record_failure(exc)

        step += 1

        now = time.perf_counter()
        if now >= next_progress_time:
            print(
                f"progress: elapsed={now - start_time:.2f}s, total={stats.total_requests()}, "
                f"success={stats.success_count}, failure={stats.failure_count}"
            )
            next_progress_time += args.progress_interval

        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    elapsed_seconds = time.perf_counter() - start_time
    if stats.success_count == 0:
        print("持续测试结束，但没有任何成功推理结果")
        stats.print_summary(elapsed_seconds)
        return 1

    print("持续测试完成，至少收到一次有效本地推理结果")
    if first_result is not None:
        print_result_summary(first_result)
    stats.print_summary(elapsed_seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main())