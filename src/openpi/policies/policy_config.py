import logging
import os
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
) -> _policy.Policy:
    """从训练好的检查点创建策略。
    
    Args:
        train_config: 训练配置，用于创建模型
        checkpoint_dir: 加载模型的目录路径
        repack_transforms: 可选的变换组，将在其他变换之前应用
        sample_kwargs: 传递给`sample_actions`方法的关键字参数。如果未提供，则使用默认参数
        default_prompt: 策略使用的默认提示词。如果输入数据中不存在提示词，将注入此默认提示词
        norm_stats: 策略使用的归一化统计信息。如果未提供，则从检查点目录加载
        pytorch_device: PyTorch模型使用的设备（如"cpu"、"cuda"、"cuda:0"）。如果为None且is_pytorch=True，
                      将尝试使用"cuda"（如果可用），否则使用"cpu"
    
    Returns:
        _policy.Policy: 创建的策略实例
    
    Note:
        该函数通过检查检查点目录中是否存在"model.safetensors"文件来自动检测模型是否为PyTorch模型
    """
    
    # 初始化重新打包的变换组，如果未提供则使用空变换组
    repack_transforms = repack_transforms or transforms.Group()
    # 如果checkpoint_dir是一个远程路径（如gs://），则下载到本地
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))

    # 通过检查是否存在model.safetensors文件来判断是否为PyTorch模型
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)

    logging.info("加载模型...")
    if is_pytorch:
        # 加载PyTorch模型
        model = train_config.model.load_pytorch(train_config, weight_path)
        # 将PaliGemma模型的部分参数转换为bfloat16精度
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    else:
        # 加载JAX模型，从检查点恢复参数并使用bfloat16数据类型
        model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))
    
    # 创建数据配置，用于构建数据流水线
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    
    # 如果未提供归一化统计信息，从检查点加载
    if norm_stats is None:
        # 从检查点加载归一化统计信息，确保策略使用与原始训练过程相同的归一化统计
        if data_config.asset_id is None:
            raise ValueError("加载归一化统计信息需要asset id。")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    # 为PyTorch模型确定使用的设备
    if is_pytorch and pytorch_device is None:
        try:
            import torch
            # 如果CUDA可用则使用GPU，否则使用CPU
            pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            pytorch_device = "cpu"

    # 创建并返回策略实例
    return _policy.Policy(
        model,  # 加载的模型
        transforms=[
            *repack_transforms.inputs,  # 输入重新打包变换
            transforms.InjectDefaultPrompt(default_prompt),  # 注入默认提示词
            *data_config.data_transforms.inputs,  # 数据输入变换
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),  # 归一化
            *data_config.model_transforms.inputs,  # 模型输入变换
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,  # 模型输出变换
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),  # 反归一化
            *data_config.data_transforms.outputs,  # 数据输出变换
            *repack_transforms.outputs,  # 输出重新打包变换
        ],
        sample_kwargs=sample_kwargs,  # 采样参数
        metadata=train_config.policy_metadata,  # 策略元数据
        is_pytorch=is_pytorch,  # 是否为PyTorch模型标志
        pytorch_device=pytorch_device if is_pytorch else None,  # PyTorch设备
    )