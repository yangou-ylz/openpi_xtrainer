#!/usr/bin/env python3
"""最小 WebSocket 假客户端。

用途：
1. 不接真实机器人
2. 不接真实相机
3. 只发送一份伪造 observation 到本机 policy server
4. 验证服务端是否能返回合法的 actions
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
import sys

import numpy as np
from openpi_client import websocket_client_policy


DEFAULT_PROMPT = "from snack cabinet grab red kebike into the yellow desk with right hand"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="最小 WebSocket 假客户端测试")
    parser.add_argument("--host", default="127.0.0.1", help="policy server 主机地址")
    parser.add_argument("--port", type=int, default=8000, help="policy server 端口")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="任务提示词")
    parser.add_argument("--image-size", type=int, default=224, help="伪造图像尺寸")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--duration-seconds", type=float, default=10.0, help="持续发送观测的总时长")
    parser.add_argument("--sleep-seconds", type=float, default=0.0, help="每次请求之间的额外休眠时间")
    parser.add_argument("--progress-interval", type=float, default=1.0, help="打印进度的时间间隔")
    parser.add_argument(
        "--dump-observation",
        action="store_true",
        help="打印第一帧发送给服务端的 observation 键名、shape、dtype",
    )
    return parser.parse_args()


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
    connect_ms: float | None = None
    success_count: int = 0
    failure_count: int = 0
    roundtrip_ms: list[float] = dataclasses.field(default_factory=list)
    policy_infer_ms: list[float] = dataclasses.field(default_factory=list)
    server_infer_ms: list[float] = dataclasses.field(default_factory=list)
    action_shapes: dict[str, int] = dataclasses.field(default_factory=dict)
    error_messages: list[str] = dataclasses.field(default_factory=list)

    def record_success(self, result: dict, roundtrip_ms: float) -> None:
        self.success_count += 1
        self.roundtrip_ms.append(roundtrip_ms)

        if "policy_timing" in result and isinstance(result["policy_timing"], dict):
            infer_ms = result["policy_timing"].get("infer_ms")
            if infer_ms is not None:
                self.policy_infer_ms.append(float(infer_ms))

        if "server_timing" in result and isinstance(result["server_timing"], dict):
            infer_ms = result["server_timing"].get("infer_ms")
            if infer_ms is not None:
                self.server_infer_ms.append(float(infer_ms))

        actions = np.asarray(result["actions"])
        shape_key = str(tuple(actions.shape))
        self.action_shapes[shape_key] = self.action_shapes.get(shape_key, 0) + 1

    def record_failure(self, exc: Exception) -> None:
        self.failure_count += 1
        message = f"{type(exc).__name__}: {exc}"
        if len(self.error_messages) < 5:
            self.error_messages.append(message)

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
        print(f"connect latency: {self.connect_ms:.2f} ms" if self.connect_ms is not None else "connect latency: n/a")
        print(f"elapsed seconds: {elapsed_seconds:.2f}")
        print(f"total requests: {self.total_requests()}")
        print(f"success count: {self.success_count}")
        print(f"failure count: {self.failure_count}")
        if elapsed_seconds > 0:
            print(f"throughput: {self.success_count / elapsed_seconds:.2f} successful req/s")
        print(f"client roundtrip: {self._format_metric(self.roundtrip_ms)}")
        print(f"policy_timing.infer_ms: {self._format_metric(self.policy_infer_ms)}")
        print(f"server_timing.infer_ms: {self._format_metric(self.server_infer_ms)}")
        print(f"action shapes: {json.dumps(self.action_shapes, ensure_ascii=False)}")
        if self.error_messages:
            print("sample errors:")
            for message in self.error_messages:
                print(f"  - {message}")


def main() -> int:
    args = parse_args()
    stats = PerformanceStats()

    print(f"connecting to websocket server: {args.host}:{args.port}")
    connect_start = time.perf_counter()
    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    stats.connect_ms = (time.perf_counter() - connect_start) * 1000.0

    metadata = client.get_server_metadata()
    print("server metadata:")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"connect latency: {stats.connect_ms:.2f} ms")

    start_time = time.perf_counter()
    next_progress_time = start_time + args.progress_interval
    step = 0
    first_result: dict | None = None

    while True:
        now = time.perf_counter()
        elapsed = now - start_time
        if elapsed >= args.duration_seconds:
            break

        observation = make_fake_observation(args.prompt, args.image_size, args.seed, step)
        if args.dump_observation and step == 0:
            print_observation_summary(observation)

        try:
            request_start = time.perf_counter()
            result = client.infer(observation)
            roundtrip_ms = (time.perf_counter() - request_start) * 1000.0

            if "actions" not in result:
                raise ValueError("服务端返回结果里没有 actions 字段")

            actions = np.asarray(result["actions"])
            if actions.ndim != 2 or actions.shape[1] != 14:
                raise ValueError(f"actions 形状异常: {actions.shape}")

            stats.record_success(result, roundtrip_ms)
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

    print("持续测试完成，至少收到一次有效推理结果")
    if first_result is not None:
        print_result_summary(first_result)
    stats.print_summary(elapsed_seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main())