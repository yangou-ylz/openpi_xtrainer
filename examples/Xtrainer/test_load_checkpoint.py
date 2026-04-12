#!/usr/bin/env python3
"""最小化检查指定 checkpoint 是否可被成功加载。

这个脚本只做一件事：
尝试根据训练配置创建 policy；如果成功创建，则说明 checkpoint 可加载。
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path


DEFAULT_CONFIG = "pi05_snack_lora_4cam"
DEFAULT_CHECKPOINT = "/home/chaijin/openpi/checkpoints/pi05_snack_lora_4cam/snack_4cam_300k/200000"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="测试 checkpoint 是否可以被成功加载")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="训练配置名")
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT, help="checkpoint 目录")
    parser.add_argument("--default-prompt", default=None, help="可选默认 prompt")
    parser.add_argument(
        "--platform",
        choices=("cpu", "gpu"),
        default="cpu",
        help="测试加载时使用的 JAX 平台；默认用 cpu，避免显存不足影响纯加载验证",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=0,
        help="当 --platform=gpu 时使用的 GPU 编号",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint_dir = Path(args.checkpoint_dir)

    if args.platform == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["JAX_PLATFORMS"] = "cuda"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_index)
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s", force=True)

    import jax

    from openpi.policies import policy_config
    from openpi.training import config as training_config

    print(f"检查配置: {args.config}")
    print(f"检查目录: {checkpoint_dir}")
    print(f"测试平台: {args.platform}")
    if args.platform == "gpu":
        print(f"可见 GPU: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"JAX backend: {jax.default_backend()}")
    print(f"JAX devices: {jax.devices()}")

    if not checkpoint_dir.exists():
        print(f"加载失败: checkpoint 目录不存在: {checkpoint_dir}")
        return 1

    try:
        train_cfg = training_config.get_config(args.config)
        policy = policy_config.create_trained_policy(
            train_cfg,
            checkpoint_dir,
            default_prompt=args.default_prompt,
        )
    except Exception as exc:
        print(f"加载失败: {type(exc).__name__}: {exc}")
        logging.exception("checkpoint 加载异常")
        if args.platform == "gpu":
            print("提示: 这是 GPU 加载失败。若只是验证 checkpoint 本身是否完整，请改用 --platform cpu。")
        return 1

    print("加载成功")
    print(f"policy 类型: {type(policy).__name__}")
    print(f"policy metadata: {policy.metadata}")
    return 0


if __name__ == "__main__":
    sys.exit(main())