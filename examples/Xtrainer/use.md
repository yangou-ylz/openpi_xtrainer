# pi0.5 训练指南

> 这份训练指南专门对应你当前这套四相机 LoRA 训练链路：
> **数据目录是 `/data2/chaijin/lerobot_v2.1_data/grab_kebike`，训练配置是 `pi05_snack_lora_4cam`。**

---

## 一、数据格式转换

### 目标

把原始 HDF5 数据转换成 openpi 训练可直接读取的 LeRobot v2.1 数据集。

当前这套训练配置要求的数据目录是：

```text
/data2/chaijin/lerobot_v2.1_data/grab_kebike
```

### 当前转换脚本的默认路径

当前转换脚本是：

```text
examples/Xtrainer/convert_hdf5_to_lerobot.py
```

它现在的默认路径已经是：

```text
输入目录: /data2/chaijin/Xtrainer_data/grab_kebike
输出根目录: /data2/chaijin/lerobot_v2.1_data
repo_id: grab_kebike
```

所以转换后，目标目录就是：

```text
/data2/chaijin/lerobot_v2.1_data/grab_kebike
```

### 推荐转换命令

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/convert_hdf5_to_lerobot.py \
  --input-dir /data2/chaijin/Xtrainer_data/grab_kebike \
  --output-root /data2/chaijin/lerobot_v2.1_data \
  --repo-id grab_kebike \
  --task "from snack cabinet grab red kebike into the yellow desk with right hand"
```

### 转换成功后应该检查什么

至少确认下面这些目录和文件存在：

```text
/data2/chaijin/lerobot_v2.1_data/grab_kebike/meta/info.json
/data2/chaijin/lerobot_v2.1_data/grab_kebike/meta/episodes.jsonl
/data2/chaijin/lerobot_v2.1_data/grab_kebike/data/chunk-000/
```

### 当前这套数据的关键格式要求

训练配置期望的数据内容是：

1. `action`: 14 维
2. `observation.state`: 14 维
3. `observation.images.cam_high`
4. `observation.images.cam_bottom`
5. `observation.images.cam_left_wrist`
6. `observation.images.cam_right_wrist`

注意：

1. 训练数据里是 `cam_bottom`
2. 推理接口里会映射成 `cam_low`
3. 这一层映射已经在训练配置里处理好了，不需要你手动改数据字段名

---

## 二、训练配置教程

### 当前对应配置

当前训练配置名是：

```text
pi05_snack_lora_4cam
```

配置定义位置：

```text
src/openpi/training/config.py
```

对应的完整配置就是这一段：

```python
TrainConfig(
  name="pi05_snack_lora_4cam",
  model=pi0_config.Pi0Config(
    pi05=True,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
    image_keys=(
      "base_0_rgb",
      "base_1_rgb",
      "left_wrist_0_rgb",
      "right_wrist_0_rgb",
    ),
  ),
  data=LeRobotSnackAlohaDataConfig(
    repo_id="/data2/chaijin/lerobot_v2.1_data/grab_kebike",
    assets=AssetsConfig(
      assets_dir="/data2/chaijin/lerobot_v2.1_data",
      asset_id="grab_kebike",
    ),
    base_config=DataConfig(prompt_from_task=True),
    default_prompt="from snack cabinet grab red kebike into the yellow desk with right hand",
  ),
  weight_loader=weight_loaders.CheckpointWeightLoader(
    "gs://openpi-assets/checkpoints/pi05_base/params"
  ),
  freeze_filter=pi0_config.Pi0Config(
    pi05=True,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
    image_keys=(
      "base_0_rgb",
      "base_1_rgb",
      "left_wrist_0_rgb",
      "right_wrist_0_rgb",
    ),
  ).get_freeze_filter(),
  batch_size=1,
  num_workers=0,
  num_train_steps=200000,
  log_interval=10,
  save_interval=5000,
  checkpoint_base_dir="/data2/chaijin/checkpoints",
  ema_decay=None,
  wandb_enabled=False,
)
```

### 配置逐项说明

#### `name="pi05_snack_lora_4cam"`

这是这套训练配置的名字。

训练时就是用这个名字启动：

```text
python scripts/train.py pi05_snack_lora_4cam
```

checkpoint 默认也会归到这个配置名下面。

#### `model=pi0_config.Pi0Config(...)`

这一段定义模型结构。

当前含义是：

1. `pi05=True`：使用 pi0.5 路线，不是别的模型变体
2. `paligemma_variant="gemma_2b_lora"`：视觉语言主干使用 2B LoRA 版本
3. `action_expert_variant="gemma_300m_lora"`：动作专家分支使用 300M LoRA 版本
4. `image_keys=(...)`：模型期望 4 路图像输入

这 4 个 `image_keys` 分别对应：

```text
base_0_rgb         -> cam_high
base_1_rgb         -> cam_bottom / 推理时映射成 cam_low
left_wrist_0_rgb   -> cam_left_wrist
right_wrist_0_rgb  -> cam_right_wrist
```

这里最重要的是顺序和数量要跟数据配置、policy 映射保持一致，不能少也不要乱换顺序。

#### `data=LeRobotSnackAlohaDataConfig(...)`

这一段定义训练数据怎么读。

##### `repo_id`

```text
/data2/chaijin/lerobot_v2.1_data/grab_kebike
```

这是训练数据集根目录。

训练时会从这里读取：

1. `meta/info.json`
2. `meta/episodes.jsonl`
3. `data/chunk-*`
4. `norm_stats.json`

##### `assets=AssetsConfig(...)`

这里控制资产目录定位。

```text
assets_dir = /data2/chaijin/lerobot_v2.1_data
asset_id = grab_kebike
```

拼起来之后，对应的资产目录就是：

```text
/data2/chaijin/lerobot_v2.1_data/grab_kebike
```

这两个字段必须和 `repo_id` 指向同一套数据。否则最常见的问题就是训练或推理找不到 `norm_stats.json`。

##### `base_config=DataConfig(prompt_from_task=True)`

这个开关表示训练时优先从数据集里的 task 字段生成 prompt。

也就是你在转换数据时写进去的 task 文本，会参与训练样本的 prompt 构造。

##### `default_prompt`

```text
from snack cabinet grab red kebike into the yellow desk with right hand
```

这是默认任务提示词。

如果某些样本没有可用 task，或者推理端需要兜底 prompt，就会回退到这个默认值。

#### `weight_loader=CheckpointWeightLoader(...)`

```text
gs://openpi-assets/checkpoints/pi05_base/params
```

这一项表示训练初始化时先加载官方 `pi05_base` 基础权重。

作用是：

1. 不是从零训练
2. 先恢复基础参数
3. 再在你的四相机数据上做 LoRA 微调

如果这一项错了，训练通常会在初始化模型参数时失败。

#### `freeze_filter=...get_freeze_filter()`

这一项定义哪些参数冻结、哪些参数参与训练。

你这里是基于同一套 `Pi0Config(...)` 动态生成 freeze filter，含义是：

1. 冻结策略和当前模型结构严格绑定
2. LoRA 该训练的部分会训练
3. 基础大参数多数保持冻结

这里不要随便手改成和 `model` 不一致的结构，否则很容易出现参数树不匹配。

#### `batch_size=1`

这是全局 batch size，不是单卡 micro batch 的别名。

当前设置适合先单卡跑通。

注意：

1. 必须能被当前可见 GPU 数整除
2. 1 卡时可以用 `1`
3. 2 卡时至少改成 `2`
4. 4 卡时至少改成 `4`

#### `num_workers=0`

这是 dataloader worker 数。

当前设成 `0` 的目的很直接：先保证稳定，减少多进程数据加载带来的额外问题。

如果后面确认训练稳定、CPU 也够，再考虑加大。

#### `num_train_steps=200000`

这是总训练步数。

当前设成 `200000`，属于正式训练量级。

如果只是 smoke test，通常临时覆盖成更小值，比如：

```text
--num-train-steps 2000
```

#### `log_interval=10`

每 10 步打印一次训练日志。

这个值小一些，方便你早期盯训练是否正常起步。

#### `save_interval=5000`

每 5000 步保存一次 checkpoint。

当前是比较稳妥的保存频率，不算太密，也不会过久不落盘。

#### `checkpoint_base_dir="/data2/chaijin/checkpoints"`

这是 checkpoint 输出根目录。

实际输出路径格式是：

```text
/data2/chaijin/checkpoints/pi05_snack_lora_4cam/<exp_name>
```

比如你训练时写：

```text
--exp_name snack_4cam_run1
```

那么目录就是：

```text
/data2/chaijin/checkpoints/pi05_snack_lora_4cam/snack_4cam_run1
```

#### `ema_decay=None`

表示当前不启用 EMA。

也就是训练过程中不额外维护一份指数滑动平均参数。

当前这样更简单，也更方便先把训练链路跑稳。

#### `wandb_enabled=False`

表示当前不启用 Weights & Biases。

训练日志只走本地控制台和本地 checkpoint，不会上报 wandb。

### `xtrainer_4camera` 训练集 / 验证集配置

如果你现在要用训练集和验证集拆分来训练，直接用新的配置：

```text
xtrainer_4camera
```

它的逻辑不是重新复制数据目录，也不是重新转换数据，而是直接在现有目录：

```text
/data2/chaijin/lerobot_v2.1_data/grab_kebike
```

上按 episode 做逻辑切分。

当前默认规则是：

1. `data.dataset_split="train"`
2. `val_data.dataset_split="val"`
3. `validation_ratio=0.1`
4. `split_seed=42`

也就是：

1. 90% episode 进入训练集
2. 10% episode 进入验证集
3. 训练只在 train split 上更新参数
4. 每隔一段步数在 val split 上计算一次 `val_loss`

你当前这套数据已经实际切分验证过：

```text
train episodes = 287
val episodes = 32
overlap = 0
total_unique = 319
```

### `xtrainer_4camera` 的默认训练命令

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=4
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py xtrainer_4camera \
  --exp_name xtrainer_4camera_run1
```

### `xtrainer_4camera` 的最推荐正式训练命令

如果你现在就是要正式开始带验证集的训练，并且尽量把 3 张 4090 的性能发挥出来，推荐直接用：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0,1,2
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py xtrainer_4camera \
  --exp_name xtrainer_4camera_3gpu_400k_run1 \
  --batch-size 6 \
  --num-workers 6 \
  --num-train-steps 400000 \
  --save-interval 50000 \
  --keep-period None \
  --eval-interval 5000 \
  --eval-batches 10 \
  --log-interval 20 \
  --fsdp-devices 1 \
  --lr-schedule.warmup-steps 2000 \
  --lr-schedule.peak-lr 2.5e-5 \
  --lr-schedule.decay-steps 400000 \
  --lr-schedule.decay-lr 2.5e-6
```

这套参数的核心含义是：

1. 用 `0,1,2` 三张空闲 4090
2. `batch_size=6`，可以被 3 张卡整除
3. `num_workers=6`，比默认更有利于把数据吞吐拉起来
4. 总训练步数 `400000`
5. 每 `50000` 步保存一次 checkpoint
6. `keep_period=None`，这样最终仍然只保留最近的 5 个模型
7. 每 `5000` 步在验证集上计算一次 `val_loss`

### 为什么这里还要额外改学习率计划

如果你把总步数拉到 `400000`，学习率计划最好不要继续用默认的：

```text
warmup_steps = 1000
peak_lr = 2.5e-5
decay_steps = 30000
decay_lr = 2.5e-6
```

因为默认 `decay_steps=30000` 对 `400000` 步训练明显太短了。

更推荐的是：

```text
warmup_steps = 2000
peak_lr = 2.5e-5
decay_steps = 400000
decay_lr = 2.5e-6
```

这样含义更直接：

1. 前 `2000` 步慢慢热身
2. 在整个 `400000` 步范围内逐步衰减学习率
3. 不会出现前 `30000` 步就把学习率几乎衰减完，后面大部分训练都在很低学习率上硬磨的情况

### 为什么不建议一上来把学习率调得更大

你现在这套训练不是从零开始，而是：

1. 先加载 `pi05_base`
2. 再做 LoRA 微调

所以这里更推荐：

1. 先保持 `peak_lr=2.5e-5`
2. 先不要改 AdamW 默认参数
3. 先把 `decay_steps` 调对

也就是说，当前真正最关键的不是把学习率抬高，而是把学习率衰减范围和总训练步数对齐。

### `xtrainer_4camera` 的默认评估行为

当前配置里还额外打开了：

```text
eval_interval = 200
eval_batches = 20
```

这表示：

1. 每训练 200 步
2. 从验证集取 20 个 batch
3. 计算平均 `val_loss`
4. 打印并记录到日志

### 带验证集训练时，脚本到底会做什么

现在这套 `xtrainer_4camera` 的训练逻辑是：

1. 训练集和验证集都来自同一个 LeRobot 目录
2. 训练时按 episode 做逻辑切分
3. `train split` 只负责更新参数
4. `val split` 只负责定期计算 `val_loss`

也就是说：

1. 验证集不是拿来更新梯度的
2. 验证集是拿来监控泛化和过拟合趋势的
3. 训练日志里会同时看到 `loss` 和 `val_loss`

这也是标准训练方式：

1. `train loss` 决定参数怎么更新
2. `val_loss` 用来判断模型是不是学得更稳、更泛化

### 如果一开始 loss 就比较低，是否正常

如果你一开始看到类似：

```text
Step 0: loss=0.1999
Step 0: val_loss=0.1276
```

这通常是正常的，不代表训练坏了。

主要原因是：

1. 你不是从零开始训练，而是从 `pi05_base` 继续微调
2. 动作和状态在训练前已经做了归一化
3. 当前 loss 是归一化空间里的平均 MSE，不是物理空间里的真实关节误差
4. 验证阶段没有训练增强，`val_loss` 比 `train loss` 略低是可能发生的

因此你更应该看的是趋势，而不是只看起点绝对值：

1. `train loss` 是否持续下降
2. `val_loss` 是否同步下降或趋稳
3. 是否出现 `train loss` 降、但 `val_loss` 明显恶化的情况

### 如果你想调整 train/val 比例

例如改成 80/20：

```bash
python scripts/train.py xtrainer_4camera \
  --exp_name xtrainer_4camera_ratio20 \
  --data.validation-ratio 0.2 \
  --val-data.validation-ratio 0.2 \
  --data.split-seed 42 \
  --val-data.split-seed 42
```

注意：

1. `data` 和 `val_data` 两边的 `validation_ratio` 必须一致
2. `data` 和 `val_data` 两边的 `split_seed` 也必须一致
3. 否则 train/val 可能不是同一套切分规则

### 导出固定 episode 切分 JSON

如果你想把这次切分固定下来，后面换机器也完全复现，先执行：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/export_train_val_split.py \
  --config-name xtrainer_4camera \
  --output examples/Xtrainer/xtrainer_4camera_split.json
```

这个脚本会输出一个 JSON，里面包含：

1. `train_episodes`
2. `val_episodes`
3. `validation_ratio`
4. `split_seed`

### 使用固定 JSON 复现训练

一旦你导出了固定 split，以后就不要再依赖动态切分，而是直接让训练配置读这个 JSON：

```bash
python scripts/train.py xtrainer_4camera \
  --exp_name xtrainer_4camera_fixedsplit \
  --data.episode-indices-path examples/Xtrainer/xtrainer_4camera_split.json \
  --val-data.episode-indices-path examples/Xtrainer/xtrainer_4camera_split.json
```

这时训练脚本会：

1. `data.dataset_split=train` 时读取 JSON 里的 `train_episodes`
2. `val_data.dataset_split=val` 时读取 JSON 里的 `val_episodes`
3. 不再依赖随机划分
4. 后面换机器也能得到完全相同的 train/val 列表

### 训练指标图表导出

训练脚本现在会自动把指标写到：

```text
/data2/chaijin/checkpoints/<config_name>/<exp_name>/metrics/metrics.csv
```

训练结束后，还会默认尝试生成图表到：

```text
/data2/chaijin/checkpoints/<config_name>/<exp_name>/plots/
```

默认会分别输出：

1. `loss`
2. `val_loss`
3. `grad_norm`
4. `param_norm`
5. `loss_overview`，用于同图比较 train loss 和 val loss

如果你想手动控制图表采样密度、坐标步长、平滑窗口，可以单独运行：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python scripts/plot_training_metrics.py \
  --metrics-file /data2/chaijin/checkpoints/xtrainer_4camera/xtrainer_4camera_run1/metrics/metrics.csv \
  --output-dir /data2/chaijin/checkpoints/xtrainer_4camera/xtrainer_4camera_run1/plots_manual \
  --point-every-steps 500 \
  --x-tick-step 2000 \
  --smoothing-window 5 \
  --formats png pdf
```

这些参数的作用是：

1. `--point-every-steps 500`：每至少 500 step 取一个点来画图
2. `--x-tick-step 2000`：x 轴主刻度每 2000 step 一个
3. `--y-tick-step`：可选，手动指定 y 轴主刻度间隔
4. `--smoothing-window 5`：5 点滑动平均，适合论文图更平滑
5. `--metrics loss val_loss`：只画指定指标

如果你只是要论文里常见的 loss 曲线，最常用命令是：

```bash
python scripts/plot_training_metrics.py \
  --metrics-file /data2/chaijin/checkpoints/xtrainer_4camera/xtrainer_4camera_run1/metrics/metrics.csv \
  --output-dir /data2/chaijin/checkpoints/xtrainer_4camera/xtrainer_4camera_run1/paper_plots \
  --metrics loss val_loss \
  --point-every-steps 500 \
  --x-tick-step 2000 \
  --smoothing-window 5
```

### 这一节里最常改的字段

如果你后面继续迭代，最常改的是这几个：

1. `repo_id`：换数据集目录时改它
2. `assets_dir` 和 `asset_id`：换 `norm_stats.json` 所在目录时一起改
3. `default_prompt`：换任务描述时改它
4. `batch_size`：换单卡或多卡时改它
5. `num_train_steps`：做 smoke test 或正式训练时改它
6. `checkpoint_base_dir`：换 checkpoint 输出盘时改它

### 当前这套配置的闭环关系

你现在这套配置已经形成固定闭环：

1. 数据读取目录：`/data2/chaijin/lerobot_v2.1_data/grab_kebike`
2. `norm_stats.json` 读取目录：`/data2/chaijin/lerobot_v2.1_data/grab_kebike`
3. 默认任务文本：`from snack cabinet grab red kebike into the yellow desk with right hand`
4. 模型输入：4 路图像 + 14 维 state + 14 维 action
5. checkpoint 输出根目录：`/data2/chaijin/checkpoints`

只要这 5 个点保持一致，这套训练配置就是闭合可用的。

---

## 三、norm_stats 计算

### 当前需要生成的目标文件

你当前要生成的是：

```text
/data2/chaijin/lerobot_v2.1_data/grab_kebike/norm_stats.json
```

### 正式计算命令

```bash
cd /home/chaijin/openpi
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=4 python scripts/compute_norm_stats.py --config-name pi05_snack_lora_4cam
```

### 小规模验证命令

如果你想先做一个小规模 smoke test：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=4 python scripts/compute_norm_stats.py --config-name pi05_snack_lora_4cam --max-frames 1000
```

### 成功时一般会看到什么

最后一般会打印类似：

```text
Writing stats to: /data2/chaijin/lerobot_v2.1_data/grab_kebike
```

然后目录里应该出现：

```text
/data2/chaijin/lerobot_v2.1_data/grab_kebike/norm_stats.json
```

### 为什么这一步很重要

pi0.5 训练和推理都会用到归一化统计。

如果这里没生成好，后面训练常见问题就是：

1. 训练能启动但读取不到 norm stats
2. 服务端推理时找不到 `norm_stats.json`
3. 训练和推理用的统计不一致

---

## 四、训练模型

### 训练入口脚本

训练脚本是：

```text
scripts/train.py
```

它使用的是配置 CLI，所以命令格式是：

```text
python scripts/train.py <config_name> [可选覆盖参数]
```

### 最推荐的单卡正式训练命令

如果你当前最稳妥地用 GPU 4 单卡训练，推荐先这样：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=4
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py pi05_snack_lora_4cam \
  --exp_name snack_4cam_run1 \
  --batch-size 1 \
  --num-train-steps 200000 \
  --save-interval 5000 \
  --log-interval 10
```

### 最推荐的单卡 smoke test 命令

如果你想先确认训练链路稳定：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=4
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py pi05_snack_lora_4cam \
  --exp_name snack_4cam_smoke \
  --batch-size 1 \
  --num-train-steps 2000 \
  --save-interval 500 \
  --log-interval 10
```

### checkpoint 会写到哪里

例如如果你设置：

```text
--exp_name snack_4cam_run1
```

那 checkpoint 会写到：

```text
/data2/chaijin/checkpoints/pi05_snack_lora_4cam/snack_4cam_run1
```

### 推荐参数设置

#### 单卡保守设置

```text
batch_size = 1
num_train_steps = 200000
save_interval = 5000
log_interval = 10
```

适合：

1. 先把整条训练链路跑稳
2. 避免多卡 batch 整除问题
3. 避免显存和数据加载问题一起叠加

#### 单卡稍积极设置

如果显存够，也可以尝试：

```text
batch_size = 2
num_train_steps = 100000 到 150000
```

但前提是先确认单卡 `batch_size=1` 能稳定跑。

### 多卡训练推荐

#### 两卡训练

两卡时最基本要求是：

1. `CUDA_VISIBLE_DEVICES` 只暴露两张卡
2. `batch_size` 必须能被 2 整除

推荐命令：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=4,5
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py pi05_snack_lora_4cam \
  --exp_name snack_4cam_2gpu \
  --batch-size 2 \
  --num-train-steps 200000 \
  --save-interval 5000 \
  --log-interval 10
```

#### 四卡训练

四卡时建议从 `batch_size=4` 起步。

推荐命令：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=4,5,6,7
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py pi05_snack_lora_4cam \
  --exp_name snack_4cam_4gpu \
  --batch-size 4 \
  --num-train-steps 200000 \
  --save-interval 5000 \
  --log-interval 10
```

#### 四卡进一步提高 batch

如果显存和数据加载都没问题，可以尝试：

```text
batch_size = 8
```

但建议按下面顺序来：

1. 先 `batch_size=4`
2. 稳定后再尝试 `batch_size=8`

### 多卡训练时最重要的注意点

#### 1. `batch_size` 必须能被当前可见卡数整除

例如：

1. 1 卡时可用 `1, 2, 4`
2. 2 卡时可用 `2, 4, 6, 8`
3. 4 卡时可用 `4, 8, 12, 16`

#### 2. 先固定 `fsdp_devices=1`

你当前阶段先把普通数据并行跑稳，不建议一上来再叠加 FSDP。

#### 3. 先关心稳定性，再关心吞吐

训练早期最常见的问题通常不是模型本身，而是：

1. 数据路径不一致
2. `norm_stats` 路径不一致
3. batch size 和 device 数不整除
4. 基础权重缓存损坏

---

## 五、训练前的最小检查清单

正式训练前，建议至少确认下面这些点：

1. `/data2/chaijin/lerobot_v2.1_data/grab_kebike` 已存在
2. `/data2/chaijin/lerobot_v2.1_data/grab_kebike/norm_stats.json` 已生成
3. `src/openpi/training/config.py` 里 `pi05_snack_lora_4cam` 的路径已经对齐当前数据目录
4. `CUDA_VISIBLE_DEVICES` 已设置成你真正要训练的卡
5. `batch_size` 能被当前可见卡数整除
6. `/data2/chaijin/checkpoints` 有足够空间写新 checkpoint

---

## 六、一套最完整的训练命令汇总

### 1. 数据转换

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/convert_hdf5_to_lerobot.py \
  --input-dir /data2/chaijin/Xtrainer_data/grab_kebike \
  --output-root /data2/chaijin/lerobot_v2.1_data \
  --repo-id grab_kebike \
  --task "from snack cabinet grab red kebike into the yellow desk with right hand"
```

### 2. 计算 norm_stats

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=4
python scripts/compute_norm_stats.py --config-name pi05_snack_lora_4cam
```

### 3. 单卡 smoke test

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=4
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py pi05_snack_lora_4cam \
  --exp_name snack_4cam_smoke \
  --batch-size 1 \
  --num-train-steps 2000 \
  --save-interval 500 \
  --log-interval 10
```

### 4. 单卡正式训练

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=4
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py pi05_snack_lora_4cam \
  --exp_name snack_4cam_run1 \
  --batch-size 1 \
  --num-train-steps 200000 \
  --save-interval 5000 \
  --log-interval 10
```

### 5. 四卡训练

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=4,5,6,7
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py pi05_snack_lora_4cam \
  --exp_name snack_4cam_4gpu \
  --batch-size 4 \
  --num-train-steps 200000 \
  --save-interval 5000 \
  --log-interval 10
```

---

# Xtrainer 本机推理服务端启动指南

> 这份文档只讲一件事：
> **在运行 `examples/Xtrainer/inference_xtrainer.py` 之前，如何先把 policy 服务端启动起来。**

---

## 一、已确认可用的 checkpoint

当前工作区里已经找到下面这个可直接使用的 checkpoint 目录：

```text
/home/chaijin/openpi/checkpoints/pi05_snack_lora_4cam/snack_4cam_300k/100000
```

这个目录下面已经包含：

```text
assets/
params/
train_state/
```

所以可以直接拿它启动服务端。

---

## 二、服务端完整启动命令

先打开一个新的终端，然后执行：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

CUDA_VISIBLE_DEVICES=0 python scripts/serve_policy.py \
  --port 8000 \
  --default_prompt "from snack cabinet grab red kebike into the yellow desk with right hand" \
  policy:checkpoint \
  --policy.config pi05_snack_lora_4cam \
  --policy.dir /home/chaijin/openpi/checkpoints/pi05_snack_lora_4cam/snack_4cam_300k/100000
```

如果你习惯用 `uv`，也可以这样：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py \
  --port 8000 \
  --default_prompt "from snack cabinet grab red kebike into the yellow desk with right hand" \
  policy:checkpoint \
  --policy.config pi05_snack_lora_4cam \
  --policy.dir /home/chaijin/openpi/checkpoints/pi05_snack_lora_4cam/snack_4cam_300k/100000
```

---

## 三、每个参数是什么意思

### `CUDA_VISIBLE_DEVICES=0`

表示服务端只使用第 0 张 GPU。

如果你本机推理就只打算占一张卡，这样最稳。

### `scripts/serve_policy.py`

这是 openpi 的 websocket policy 服务启动入口。

它会做这几件事：

1. 按你指定的 config 创建 policy
2. 从 checkpoint 目录加载参数
3. 在本机启动 websocket 服务
4. 等待客户端发送 observation
5. 返回 `result["actions"]`

### `--port 8000`

服务监听端口。

你的客户端脚本 `examples/Xtrainer/inference_xtrainer.py` 默认也是连 `127.0.0.1:8000`，所以这里保持 `8000` 最方便。

### `--default_prompt`

默认任务提示词。

即使客户端通常也会传 `prompt`，这里仍然建议填上，作为服务端兜底。

### `policy:checkpoint`

表示这次不是用默认内置模型，而是从你自己的 checkpoint 启动。

### `--policy.config pi05_snack_lora_4cam`

这一步非常关键。

它告诉服务端：
**要按你自定义的四相机 LoRA 配置来创建 policy。**

这意味着服务端会按下面这套输入协议理解客户端发来的 observation：

```text
state
images.cam_high
images.cam_low
images.cam_left_wrist
images.cam_right_wrist
prompt
```

### `--policy.dir .../100000`

这是实际加载的 checkpoint 路径。

只要这个目录里有 `params/` 和相关状态文件，就可以启动。

---

## 四、启动成功后，终端通常会看到什么

正常情况下，服务端启动后不会立刻退出，而是会一直挂着等待客户端连接。

你通常会看到类似下面这些信息：

```text
INFO:root:创建服务器 (主机名: ..., IP地址: ...)
INFO:websockets.server:server listening on 0.0.0.0:8000
```

当客户端 `examples/Xtrainer/inference_xtrainer.py` 连上来之后，服务端通常还会继续出现类似输出：

```text
INFO:openpi.serving.websocket_policy_server:Connection from ('127.0.0.1', xxxx) opened
```

这说明：

1. 服务端已经成功启动
2. 端口已经监听成功
3. 客户端已经连接上 websocket

---

## 五、如果一切正常，接下来客户端会出现什么

然后你再在另一个终端运行客户端：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/inference_xtrainer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --dry-run \
  --debug-dump
```


如果通信正常，客户端这边一般会看到：

```text
等待策略服务器元数据...
策略服务器元数据: {...}
等待四个摄像头帧...
检查初始机器人状态...
开始预热 1/2
预热 1/2: 动作形状=(T, 14)
```

如果你打开了 `--debug-dump`，还会继续看到：

1. observation 的键名、shape、dtype
2. result 的键名、shape、dtype
3. 前两帧动作值

这就说明：

1. websocket 通了
2. 服务端成功收到了你的 observation
3. 模型成功返回了动作块

---

## 六、如果启动失败，优先看哪里

### 情况 1：服务端直接报 checkpoint 路径错误

优先检查：

```text
/home/chaijin/openpi/checkpoints/pi05_snack_lora_4cam/snack_4cam_300k/100000
```

是否真实存在，且里面是否有：

```text
params/
train_state/
assets/
```

### 情况 2：服务端启动了，但客户端连不上

优先检查：

1. 服务端是否真的还挂在前台运行
2. 服务端端口是不是 `8000`
3. 客户端是否连接 `127.0.0.1:8000`
4. 是否有其他程序占用了 `8000`

### 情况 3：客户端连上了，但 infer 时报错

优先检查：

1. 客户端发的 observation 键名是否正确
2. `state` 是否是 14 维
3. 四路图像键名是否为：

```text
cam_high
cam_low
cam_left_wrist
cam_right_wrist
```

---

## 七、最推荐的启动顺序

### 第一步：先启动服务端

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

CUDA_VISIBLE_DEVICES=0 python scripts/serve_policy.py \
  --port 8000 \
  --default_prompt "from snack cabinet grab red kebike into the yellow desk with right hand" \
  policy:checkpoint \
  --policy.config pi05_snack_lora_4cam \
  --policy.dir /home/chaijin/openpi/checkpoints/pi05_snack_lora_4cam/snack_4cam_300k/100000
```

### 第二步：再启动客户端做干跑验证

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/inference_xtrainer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --dry-run \
  --debug-dump
```

### 第三步：确认通信正常后，再去掉 `--dry-run`

```bash
python examples/Xtrainer/inference_xtrainer.py \
  --host 127.0.0.1 \
  --port 8000
```

---

## 八、一句话结论

你现在可以直接先运行这条服务端命令：

```bash
cd /home/chaijin/openpi && source .venv/bin/activate && CUDA_VISIBLE_DEVICES=0 python scripts/serve_policy.py --port 8000 --default_prompt "from snack cabinet grab red kebike into the yellow desk with right hand" policy:checkpoint --policy.config pi05_snack_lora_4cam --policy.dir /home/chaijin/openpi/checkpoints/pi05_snack_lora_4cam/snack_4cam_300k/100000
```

只要它启动后不退出，并显示开始监听 `0.0.0.0:8000`，就说明服务端已经准备好，可以让 `inference_xtrainer.py` 连过来了。

---

## 九、三个测试脚本的联调手册

这一节专门讲下面三个脚本怎么配合使用：

```text
examples/Xtrainer/test_load_checkpoint.py
examples/Xtrainer/test_websocket_infer.py
examples/Xtrainer/test_local_policy_infer.py
```

它们分别解决的问题不同：

1. `test_load_checkpoint.py`：只检查 checkpoint 能不能被成功加载
2. `test_websocket_infer.py`：检查 websocket 服务端能不能真正收 observation 并返回 actions
3. `test_local_policy_infer.py`：绕过 websocket，直接测本地 policy 推理上限

---

## 十、推荐联调顺序

建议按下面顺序排查，不要一上来直接接真实机器人：

### 第一步：先测 checkpoint 能否加载

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/test_load_checkpoint.py --platform cpu
```

如果你想进一步确认某一张 GPU 能否加载，也可以这样：

```bash
python examples/Xtrainer/test_load_checkpoint.py --platform gpu --device-index 4
```

### 第二步：再启动服务端

当前你已经验证过更合适的卡是 GPU 4，所以建议固定这样启动：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=4
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/serve_policy.py \
  --port 8000 \
  --default_prompt "from snack cabinet grab red kebike into the yellow desk with right hand" \
  policy:checkpoint \
  --policy.config pi05_snack_lora_4cam \
  --policy.dir /home/chaijin/openpi/checkpoints/pi05_snack_lora_4cam/snack_4cam_300k/200000
```

### 第三步：用假客户端测试 websocket 推理链路

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/test_websocket_infer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --duration-seconds 10 \
  --sleep-seconds 0.0 \
  --progress-interval 1.0 \
  --dump-observation
```

### 第四步：再测本地直推上限

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/test_local_policy_infer.py \
  --device-index 4 \
  --warmup-requests 1 \
  --duration-seconds 10 \
  --progress-interval 1.0 \
  --dump-observation
```

如果你想尽量测纯推理上限，再加：

```bash
python examples/Xtrainer/test_local_policy_infer.py \
  --device-index 4 \
  --warmup-requests 1 \
  --duration-seconds 10 \
  --progress-interval 1.0 \
  --reuse-observation
```

---

## 十一、test_load_checkpoint.py 的用途和结果判断

### 作用

这个脚本用于确认：

1. checkpoint 目录存在
2. `params` 能恢复
3. 模型能按当前配置成功加载
4. GPU 是否有足够显存承载该模型

### 推荐命令

先测 CPU：

```bash
python examples/Xtrainer/test_load_checkpoint.py --platform cpu
```

再测指定 GPU：

```bash
python examples/Xtrainer/test_load_checkpoint.py --platform gpu --device-index 4
```

### 成功时一般会看到什么

```text
检查配置: pi05_snack_lora_4cam
检查目录: .../200000
测试平台: gpu
JAX backend: gpu
JAX devices: [CudaDevice(id=0)]
...
加载成功
policy 类型: Policy
policy metadata: {}
```

### 失败时怎么理解

#### 如果报 `Out of memory`

说明：

1. checkpoint 本身不一定坏
2. 只是当前 GPU 显存不够
3. 应该换卡，或者先用 CPU 验证

#### 如果报 `norm_stats.json` 路径错误

说明：

1. `asset_id` 和 checkpoint 里的资产目录名不一致
2. 需要修正配置里的 `asset_id`

---

## 十二、test_websocket_infer.py 的用途和结果判断

### 作用

这个脚本用于确认：

1. websocket 服务端是否真的工作正常
2. observation 格式是否被服务端接受
3. 服务端是否能稳定返回 `actions`
4. websocket 路径下的部署性能大概是多少

### 推荐命令

```bash
python examples/Xtrainer/test_websocket_infer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --duration-seconds 10 \
  --sleep-seconds 0.0 \
  --progress-interval 1.0 \
  --dump-observation
```

### 成功时一般会看到什么

```text
connecting to websocket server: 127.0.0.1:8000
server metadata:
{}
connect latency: 3.xx ms
observation summary:
  - state: shape=(14,), dtype=float32
  - images.cam_high: shape=(3, 224, 224), dtype=uint8
...
progress: elapsed=1.0xs, total=..., success=..., failure=0
...
持续测试完成，至少收到一次有效推理结果
result summary:
  - actions: shape=(50, 14), dtype=float64
  - policy_timing.infer_ms: shape=(), dtype=float64
  - server_timing.infer_ms: shape=(), dtype=float64
=== performance summary ===
...
```

### 当前你已经测到的典型结果

你当前环境的一个参考结果是：

1. 成功次数：91
2. 失败次数：0
3. websocket 吞吐：约 `9.01 req/s`
4. `client roundtrip` 平均约 `108 ms`
5. `server_timing.infer_ms` 平均约 `105 ms`
6. `policy_timing.infer_ms` 平均约 `10 ms`

### 如何理解这些数值

这说明：

1. websocket 通信链路是稳定的
2. 服务端真正的模型前向不是主要瓶颈
3. 大头开销在服务端整条推理流水线，而不是网络本身

---

## 十三、test_local_policy_infer.py 的用途和结果判断

### 作用

这个脚本用于确认：

1. 去掉 websocket 之后，本地进程内推理上限是多少
2. 真正的性能瓶颈是不是通信层
3. 模型前向时间和非模型开销各占多少

### 推荐命令

```bash
python examples/Xtrainer/test_local_policy_infer.py \
  --device-index 4 \
  --warmup-requests 1 \
  --duration-seconds 10 \
  --progress-interval 1.0 \
  --dump-observation
```

如果你想尽量减少 observation 构造影响，再测一次：

```bash
python examples/Xtrainer/test_local_policy_infer.py \
  --device-index 4 \
  --warmup-requests 1 \
  --duration-seconds 10 \
  --progress-interval 1.0 \
  --reuse-observation
```

### 成功时一般会看到什么

```text
loading local policy on GPU 4 ...
JAX backend: gpu
JAX devices: [CudaDevice(id=0)]
policy load latency: ... ms
running warmup requests: 1
warmup 1/1: local_infer_ms=..., policy_infer_ms=...
progress: elapsed=1.0xs, total=..., success=..., failure=0
...
=== performance summary ===
...
```

### 当前你已经测到的典型结果

你当前环境的一个参考结果是：

1. 成功次数：97
2. 失败次数：0
3. 本地直推吞吐：约 `9.63 req/s`
4. `local policy.infer total` 平均约 `103 ms`
5. `policy_timing.infer_ms` 平均约 `9.5 ms`
6. `non-model overhead` 平均约 `93 ms`

### 如何理解这些数值

这说明：

1. 去掉 websocket 后，性能只小幅提升
2. 当前瓶颈不在 websocket 通信层
3. 当前大头时间花在 `Policy.infer()` 的非模型部分

---

## 十四、三份测试脚本应该怎么配合看结果

### 情况 1：`test_load_checkpoint.py` 成功，`test_websocket_infer.py` 失败

说明：

1. 模型能加载
2. 问题更可能在服务端启动、端口、websocket 链路、observation 格式

### 情况 2：`test_websocket_infer.py` 成功，但 `inference_xtrainer.py` 失败

说明：

1. 模型和服务端没问题
2. 问题更可能在真实相机、真实 state、动作执行或机器人接口层

### 情况 3：`test_websocket_infer.py` 和 `test_local_policy_infer.py` 吞吐都差不多

说明：

1. websocket 不是主要瓶颈
2. 优先优化本地 `Policy.infer()` 的整体流水线，而不是优先改通信架构

### 情况 4：`test_local_policy_infer.py` 明显快很多

说明：

1. websocket 服务层有较明显额外开销
2. 可以考虑把最终部署改为本机直接加载 policy

---

## 十五、当前阶段最实用的判断结论

结合你当前已经跑出来的结果，可以先得到这些结论：

1. checkpoint 可以在 GPU 4 上成功加载
2. 服务端可以成功启动并监听 `8000`
3. websocket 假客户端可以稳定返回 `actions`
4. 本地直推和 websocket 吞吐接近，说明 websocket 不是主要瓶颈
5. 当前模型核心前向时间大约只有 `10 ms`
6. 主要耗时在推理前后处理链路，而不是模型前向本身

---

## 十六、一套最完整的联调命令汇总

### 1. 先测 checkpoint 加载

```bash
cd /home/chaijin/openpi
source .venv/bin/activate
python examples/Xtrainer/test_load_checkpoint.py --platform gpu --device-index 4
```

### 2. 启动服务端

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=4
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/serve_policy.py \
  --port 8000 \
  --default_prompt "from snack cabinet grab red kebike into the yellow desk with right hand" \
  policy:checkpoint \
  --policy.config pi05_snack_lora_4cam \
  --policy.dir /home/chaijin/openpi/checkpoints/pi05_snack_lora_4cam/snack_4cam_300k/200000
```

### 3. 测 websocket 推理

```bash
cd /home/chaijin/openpi
source .venv/bin/activate
python examples/Xtrainer/test_websocket_infer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --duration-seconds 10 \
  --sleep-seconds 0.0 \
  --progress-interval 1.0 \
  --dump-observation
```

### 4. 测本地直推上限

```bash
cd /home/chaijin/openpi
source .venv/bin/activate
python examples/Xtrainer/test_local_policy_infer.py \
  --device-index 4 \
  --warmup-requests 1 \
  --duration-seconds 10 \
  --progress-interval 1.0 \
  --dump-observation
```

### 5. 最后再接真实客户端 dry-run

```bash
cd /home/chaijin/openpi
source .venv/bin/activate
python examples/Xtrainer/inference_xtrainer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --dry-run \
  --debug-dump
```


---

# 十七、训练指标绘图与分析命令教程

这一节专门讲训练完成后，如何把：

1. `loss`
2. `val_loss`
3. `grad_norm`
4. `param_norm`

这些指标画成图，并额外生成：

1. 自动总结
2. 指标分析报告
3. 参考结论

训练脚本会自动把指标写到：

```text
/data2/chaijin/checkpoints/<config_name>/<exp_name>/metrics/metrics.csv
```

例如你训练的是：

```text
xtrainer_4camera_3gpu_400k_run1
```

那么默认指标文件就是：

```text
/data2/chaijin/checkpoints/xtrainer_4camera/xtrainer_4camera_3gpu_400k_run1/metrics/metrics.csv
```

---

## 一、默认会生成什么图

当前绘图脚本默认可以生成这些图：

1. `loss`：训练损失曲线
2. `val_loss`：验证损失曲线
3. `grad_norm`：梯度范数曲线
4. `param_norm`：参数范数曲线
5. `loss_overview`：训练损失和验证损失放在同一张图里对比
6. `dashboard`：多指标总览图

除了图之外，还会生成：

1. `summary.json`：结构化指标总结
2. `summary.md`：适合直接阅读的文字总结

---

## 二、最常用的基础绘图命令

如果你只是想把当前训练的 `loss` 和 `val_loss` 画出来，最常用命令是：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python scripts/plot_training_metrics.py \
  --metrics-file /data2/chaijin/checkpoints/xtrainer_4camera/xtrainer_4camera_3gpu_400k_run1/metrics/metrics.csv \
  --output-dir /data2/chaijin/checkpoints/xtrainer_4camera/xtrainer_4camera_3gpu_400k_run1/paper_plots \
  --metrics loss val_loss \
  --point-every-steps 500 \
  --x-tick-step 5000 \
  --smoothing-window 5 \
  --formats png pdf \
  --summary-formats json md
```

这条命令通常会生成：

1. `loss.png` / `loss.pdf`
2. `val_loss.png` / `val_loss.pdf`
3. `loss_overview.png` / `loss_overview.pdf`
4. `dashboard.png` / `dashboard.pdf`
5. `summary.json`
6. `summary.md`

---

## 三、更完整的推荐分析命令

如果你想把训练损失、验证损失、梯度范数、参数范数都一起分析，并且输出更适合论文参考的图，推荐这样：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python scripts/plot_training_metrics.py \
  --metrics-file /data2/chaijin/checkpoints/xtrainer_4camera/xtrainer_4camera_3gpu_80k_v2/metrics/metrics.csv \
  --output-dir /data2/chaijin/checkpoints/xtrainer_4camera/xtrainer_4camera_3gpu_80k_v2/evaluator_report \
  --metrics loss val_loss grad_norm param_norm \
  --chart-type area \
  --metric-colors loss=#1f77b4 val_loss=#d62728 grad_norm=#2ca02c param_norm=#9467bd \
  --metric-markers loss=o val_loss=s grad_norm=^ param_norm=D \
  --point-every-steps 500 \
  --x-tick-step 5000 \
  --smoothing-window 5 \
  --formats png pdf \
  --summary-formats json md
```

这条命令的重点是：

1. 会画更多指标
2. 会生成 dashboard 总览图
3. 会输出 JSON 和 Markdown 两种总结报告
4. 会自动给出参考性分析结论

---

## 四、每个参数是什么意思

### `--metrics-file`

训练产生的指标文件路径。

例如：

```text
/data2/chaijin/checkpoints/xtrainer_4camera/xtrainer_4camera_3gpu_400k_run1/metrics/metrics.csv
```

### `--output-dir`

图和总结报告的输出目录。

例如：

```text
/data2/chaijin/checkpoints/xtrainer_4camera/xtrainer_4camera_3gpu_400k_run1/evaluator_report
```

### `--metrics`

指定要分析哪些指标。

常见可选项有：

1. `loss`
2. `val_loss`
3. `grad_norm`
4. `param_norm`

例如：

```bash
--metrics loss val_loss grad_norm param_norm
```

### `--chart-type`

指定图表类型。

当前支持：

1. `line`
2. `scatter`
3. `line+scatter`
4. `area`
5. `step`

一般建议：

1. 看训练趋势时用 `line+scatter`
2. 做论文展示时可以试 `area`
3. 想强调离散采样点时可以试 `scatter`

### `--metric-colors`

给不同指标指定颜色。

格式是：

```bash
--metric-colors loss=#1f77b4 val_loss=#d62728 grad_norm=#2ca02c param_norm=#9467bd
```

### `--metric-markers`

给不同指标指定点形。

格式是：

```bash
--metric-markers loss=o val_loss=s grad_norm=^ param_norm=D
```

常见 marker 含义：

1. `o`：圆点
2. `s`：方点
3. `^`：三角形
4. `D`：菱形

### `--point-every-steps`

控制每隔多少 step 取一个点来画图。

例如：

```bash
--point-every-steps 500
```

表示至少每 500 步保留一个点。

这个参数主要影响：

1. 图上点的密度
2. 长时间训练曲线是否过于拥挤

### `--x-tick-step`

控制 x 轴主刻度间隔。

例如：

```bash
--x-tick-step 5000
```

表示 x 轴每 `5000` 步显示一个主刻度。

### `--y-tick-step`

控制 y 轴主刻度间隔。

例如：

```bash
--y-tick-step 0.02
```

如果不写，就让脚本自动决定。

### `--smoothing-window`

控制滑动平均窗口。

例如：

```bash
--smoothing-window 5
```

表示用 5 个点做一次滑动平均。

一般建议：

1. 看原始波动时可以设成 `1`
2. 论文图更常用 `5`
3. 如果波动特别大，也可以试 `10`

### `--formats`

控制输出格式。

例如：

```bash
--formats png pdf
```

常见选择：

1. `png`：方便快速查看
2. `pdf`：适合论文排版
3. `svg`：适合进一步做矢量编辑

### `--summary-formats`

控制总结报告输出格式。

例如：

```bash
--summary-formats json md
```

一般含义是：

1. `json`：给程序或后续分析脚本读取
2. `md`：给人直接看

---

## 五、自动总结里会写什么

当前总结报告会自动统计：

1. 每个指标的起点和终点
2. 每个指标的最小值和最小值出现的 step
3. 每个指标的最大值和最大值出现的 step
4. 整体变化量
5. 相对变化百分比
6. 每 1000 step 的趋势斜率
7. 均值和标准差

除此之外，还会自动生成参考结论，例如：

1. 训练损失是否整体下降
2. 最佳 `val_loss` 出现在什么 step
3. 是否出现过拟合信号
4. 当前 `val_loss - train loss` 的 gap 大概有多大
5. `grad_norm` 是否有异常波动风险

---

## 六、最实用的几套命令模板

### 1. 只画 loss 和 val_loss

```bash
python scripts/plot_training_metrics.py \
  --metrics loss val_loss \
  --point-every-steps 500 \
  --x-tick-step 5000 \
  --smoothing-window 5
```

### 2. 画完整训练分析图

```bash
python scripts/plot_training_metrics.py \
  --metrics loss val_loss grad_norm param_norm \
  --chart-type area \
  --point-every-steps 500 \
  --x-tick-step 5000 \
  --smoothing-window 5 \
  --formats png pdf \
  --summary-formats json md
```

### 3. 尽量保留原始点，不做平滑

```bash
python scripts/plot_training_metrics.py \
  --metrics loss val_loss \
  --chart-type line+scatter \
  --point-every-steps 1 \
  --smoothing-window 1
```

### 4. 强调论文展示效果

```bash
python scripts/plot_training_metrics.py \
  --metrics loss val_loss grad_norm param_norm \
  --chart-type area \
  --metric-colors loss=#1f77b4 val_loss=#d62728 grad_norm=#2ca02c param_norm=#9467bd \
  --metric-markers loss=o val_loss=s grad_norm=^ param_norm=D \
  --point-every-steps 500 \
  --x-tick-step 5000 \
  --smoothing-window 5 \
  --formats png pdf
```

---

## 七、一句话结论

如果你现在只是想做最标准、最稳妥的训练结果分析，直接运行：

```bash
python scripts/plot_training_metrics.py \
  --metrics loss val_loss grad_norm param_norm \
  --chart-type area \
  --point-every-steps 500 \
  --x-tick-step 5000 \
  --smoothing-window 5 \
  --formats png pdf \
  --summary-formats json md
```

它会同时给你：

1. 单指标图
2. 训练 / 验证对比图
3. dashboard 总览图
4. JSON 总结
5. Markdown 结论报告

---

## 八、单臂三摄像头完整命令链路

这一节对应新增的单臂方案：

1. 数据转换脚本：`examples/Xtrainer/convert_hdf5_to_lerobot_single_arm.py`
2. 训练配置：`xtrainer_rightarm_3camera`
3. 推理模式：`--single-arm-right`

### 1. 单臂数据转换

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/convert_hdf5_to_lerobot_single_arm.py \
  --input_dir /data2/chaijin/Xtrainer_data/grab_kebike \
  --output_root /data2/chaijin/lerobot_v2.1_data \
  --repo_id grab_kebike_rightarm \
  --task "from snack cabinet grab red kebike into the yellow desk with right hand"
```

转换后目标目录：

```text
/data2/chaijin/lerobot_v2.1_data/grab_kebike_rightarm
```

### 2. 单臂计算 norm_stats

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0
python scripts/compute_norm_stats.py --config-name xtrainer_rightarm_3camera
```

### 3. 单臂训练（3卡推荐）

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0,1,2
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py xtrainer_rightarm_3camera \
  --exp_name xtrainer_rightarm_3camera_run1 \
  --batch-size 6 \
  --num-workers 6 \
  --num-train-steps 50000 \
  --save-interval 2000 \
  --keep-period 2000 \
  --eval-interval 500 \
  --eval-batches 20 \
  --log-interval 20 \
  --lr-schedule.warmup-steps 2000 \
  --lr-schedule.peak-lr 1.5e-5 \
  --lr-schedule.decay-steps 50000 \
  --lr-schedule.decay-lr 1e-6 \
  --max_to_keep 10
```

### 4. 单臂服务端启动

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

CUDA_VISIBLE_DEVICES=0 python scripts/serve_policy.py \
  --port 8000 \
  --default_prompt "from snack cabinet grab green leshi chip bag and put it into the yellow desk with right hand" \
  policy:checkpoint \
  --policy.config xtrainer_rightarm_3camera_leshi \
  --policy.dir /media/ai/TSD302/model/pi0.5/grab_leshi/80000
```

### 5. 单臂推理客户端（真实机器人）

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/inference_xtrainer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --single-arm-right \
  --robot-host 127.0.0.1 \
  --robot-port 6001 \
  --control-freq 20 \
  --speed-scale 1.4 \
  --replan-steps 10 \
  --smooth-max-step 0.0015 \
  --smooth-min-substeps 2 \
  --interp-target-hz 0 \
  --show-img
```

### 6. 单臂 dry-run 联调（不下发机器人）

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/inference_xtrainer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --single-arm-right \
  --dry-run \
  --debug-dump \
  --show-img
```

### 7. 单臂模式行为说明

1. 观测输入：仅右臂 7 维状态 + 三路图像（top、bottom、right_wrist）
2. 左腕相机：不回传给策略，不显示在视频拼接窗口
3. 动作输出：策略输出右臂 7 维；执行前扩展成 14 维，左臂使用锁定值保持不动

---

## 九、多任务单模型训练与推理（market 方案）

这一节对应新增的多任务方案：

1. 数据合并脚本：`examples/Xtrainer/merge_market_datasets.py`
2. 训练配置：`xtrainer_3cam_market`
3. 推理模式：和单臂三摄像头相同，区别是客户端通过 `--prompt` 切换任务

### 为什么需要这个方案

当前单任务方案的问题是：

1. 每个抓取目标训练一个独立模型
2. 部署时同一时间只能加载一个模型
3. 切换目标需要重启服务端、重新加载参数、重新预热
4. 每次加载耗时数十秒，无法满足连续多品类抓取需求

多任务方案的目标是：

1. 把多个单任务数据集合并成一个
2. 每个 episode 保留各自的 task prompt
3. 训练时模型同时学会多种 prompt 对应的动作
4. 推理时客户端发送不同 prompt，模型输出对应动作
5. 全程不需要重启服务端

### 当前合并的三个数据集

```text
数据集 1：/data2/chaijin/lerobot_v2.1_data/grab_leshi_rightarm
  task_index = 0
  prompt = "from snack cabinet grab green leshi chip bag and put it into the yellow desk with right hand"
  episodes = 103，frames = 33969

数据集 2：/data2/chaijin/lerobot_v2.1_data/grab_kebike_rightarm
  task_index = 1
  prompt = "from snack cabinet grab red kebike chip and put it into the yellow desk with right hand"
  episodes = 319，frames = 92757

数据集 3：/data2/chaijin/lerobot_v2.1_data/grab_coke_100-200_rightarm
  task_index = 2
  prompt = "from snack cabinet grab black pepsi coke and put it into the yellow desk with right hand"
  episodes = 107，frames = 29876
```

合并后：

```text
输出目录：/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm
总 episodes = 529
总 frames = 156602
总 tasks = 3
```

### 多任务训练的核心原理

训练配置中的关键设置是：

```python
base_config=DataConfig(prompt_from_task=True)
```

并且 **不设置 `default_prompt`**。

这两点配合的含义是：

1. `prompt_from_task=True`：训练时，数据加载器会读取每个样本的 `task_index` 列
2. 然后从合并数据集的 `tasks.jsonl` 里查出对应 prompt 字符串
3. 自动写入 `data["prompt"]` 字段
4. 模型在同一次训练中见到 3 种不同的 prompt
5. 学会了 "不同 prompt → 不同动作轨迹" 的映射

推理时：

1. 客户端发送的 obs dict 里携带 `"prompt"` 字段
2. 服务端的 `InjectDefaultPrompt(None)` 发现 prompt 已存在，不会覆盖
3. 模型根据收到的 prompt 输出对应动作

### 和单任务配置的关键区别

| 项目 | 单任务配置（如 `xtrainer_rightarm_3camera`） | 多任务配置 `xtrainer_3cam_market` |
|---|---|---|
| 数据集 | 单任务，1 个 prompt | 合并后 3 个任务，3 个 prompt |
| `default_prompt` | 写死一个固定 prompt | **不设**（`None`） |
| `prompt_from_task` | `True`（但只有 1 个 task 没区别） | `True`，训练时每个样本自动取对应 prompt |
| 推理行为 | prompt 无所谓，只学了一个任务 | 靠客户端发不同 prompt 切换任务 |
| 服务端启动 | 通常带 `--default_prompt` | **不带** `--default_prompt` |

---

### 1. 合并数据集

合并脚本是：

```text
examples/Xtrainer/merge_market_datasets.py
```

它的作用是：

1. 依次读取 3 个源数据集的所有 parquet 文件
2. 更新每个文件里的 `episode_index`、`task_index`、`index` 三列
3. 按新编号写入合并输出目录
4. 生成合并后的 `tasks.jsonl`、`episodes.jsonl`、`episodes_stats.jsonl`、`info.json`

运行命令：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/merge_market_datasets.py
```

成功后应该检查这些文件存在：

```text
/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm/meta/info.json
/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm/meta/tasks.jsonl
/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm/meta/episodes.jsonl
/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm/meta/episodes_stats.jsonl
/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm/data/chunk-000/
```

验证 `tasks.jsonl` 内容应该是 3 行：

```bash
cat /data2/chaijin/lerobot_v2.1_data/market_3task_rightarm/meta/tasks.jsonl
```

期望输出类似：

```json
{"task_index": 0, "task": "from snack cabinet grab green leshi chip bag and put it into the yellow desk with right hand"}
{"task_index": 1, "task": "from snack cabinet grab red kebike chip and put it into the yellow desk with right hand"}
{"task_index": 2, "task": "from snack cabinet grab black pepsi coke and put it into the yellow desk with right hand"}
```

注意：

1. 如果输出目录已存在，脚本会拒绝覆盖并退出
2. 如果需要重新合并，先手动删除输出目录

### 2. 计算 norm_stats

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0
python scripts/compute_norm_stats.py --config-name xtrainer_3cam_market
```

成功后应该出现：

```text
/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm/norm_stats.json
```

这里的 norm_stats 是在合并后的全部 3 个任务数据上统计的。

这很重要：

1. 训练和推理都用同一份 norm_stats
2. 统计范围覆盖了所有任务的动作和状态空间
3. 不能用单任务的 norm_stats 代替

### 3. 训练（3 卡推荐）

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0,1,2
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py xtrainer_3cam_market \
  --exp_name market_3task_run1 \
  --batch-size 6 \
  --num-workers 6 \
  --num-train-steps 100000 \
  --save-interval 5000 \
  --keep-period 5000 \
  --eval-interval 500 \
  --eval-batches 20 \
  --log-interval 20 \
  --lr-schedule.warmup-steps 2000 \
  --lr-schedule.peak-lr 2.5e-5 \
  --lr-schedule.decay-steps 100000 \
  --lr-schedule.decay-lr 2.5e-6 \
  --max_to_keep 10
```

checkpoint 会写到：

```text
/data2/chaijin/checkpoints/xtrainer_3cam_market/market_3task_run1
```

如果只是先做 smoke test：

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/train.py xtrainer_3cam_market \
  --exp_name market_3task_smoke \
  --batch-size 3 \
  --num-train-steps 2000 \
  --save-interval 500 \
  --log-interval 10
```

### 4. 多任务服务端启动

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

CUDA_VISIBLE_DEVICES=0 python scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config xtrainer_3cam_market \
  --policy.dir /data2/chaijin/checkpoints/xtrainer_3cam_market/market_3task_run1/<step>
```

把 `<step>` 替换成实际的 checkpoint step 号，例如 `50000`。

注意这里和单任务启动的关键区别：

1. **不传 `--default_prompt`**
2. 因为多任务场景下 prompt 必须由客户端每次请求携带
3. 如果传了固定的 `default_prompt`，当客户端不传 prompt 时会回退到这个默认值，可能导致行为不符预期

### 5. 多任务客户端推理

客户端脚本和单臂三摄像头完全相同，区别只在 `--prompt` 参数。

#### 抓乐事薯片

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/inference_xtrainer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --single-arm-right \
  --prompt "from snack cabinet grab green leshi chip bag and put it into the yellow desk with right hand"
```

#### 抓可比克薯片

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/inference_xtrainer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --single-arm-right \
  --prompt "from snack cabinet grab red kebike chip and put it into the yellow desk with right hand"
```

#### 抓百事可乐

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/inference_xtrainer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --single-arm-right \
  --prompt "from snack cabinet grab black pepsi coke and put it into the yellow desk with right hand"
```

#### dry-run 验证

```bash
cd /home/chaijin/openpi
source .venv/bin/activate

python examples/Xtrainer/inference_xtrainer.py \
  --host 127.0.0.1 \
  --port 8000 \
  --single-arm-right \
  --dry-run \
  --debug-dump \
  --prompt "from snack cabinet grab green leshi chip bag and put it into the yellow desk with right hand"
```

### 6. 客户端发送的数据格式

客户端每次推理调用时，发送给服务端的 observation dict 结构如下：

```python
obs = {
    "state": np.array([j1, j2, j3, j4, j5, j6, gripper], dtype=np.float32),  # shape (7,)
    "images": {
        "cam_high":        np.ndarray,  # shape (3, 224, 224), dtype uint8, RGB
        "cam_low":         np.ndarray,  # shape (3, 224, 224), dtype uint8, RGB
        "cam_right_wrist": np.ndarray,  # shape (3, 224, 224), dtype uint8, RGB
    },
    "prompt": "from snack cabinet grab green leshi chip bag and put it into the yellow desk with right hand",
}
```

服务端返回的 result dict 结构如下：

```python
result = {
    "actions": np.ndarray,       # shape (horizon, 7), dtype float64
    "server_timing": {
        "infer_ms": float,       # 推理耗时（毫秒）
        "prev_total_ms": float,  # 上一次循环总耗时（毫秒）
    },
}
```

切换任务只需要改 `obs["prompt"]` 的值，其他字段完全不变。

### 7. 语音 AI agent 动态切换任务的集成方式

如果你的上层业务是语音 AI agent 动态派发机器人任务，集成方式是：

1. 服务端只启动一次，加载多任务模型，保持常驻
2. AI agent 根据语音指令解析出商品名称
3. 将商品名称映射到对应的 prompt 字符串
4. 客户端在每轮推理循环的 `build_observation()` 里填入当前 prompt
5. 不需要重启服务端、不需要重新加载模型、不需要预热

示例映射表：

```python
PROMPT_MAP = {
    "乐事薯片": "from snack cabinet grab green leshi chip bag and put it into the yellow desk with right hand",
    "可比克薯片": "from snack cabinet grab red kebike chip and put it into the yellow desk with right hand",
    "百事可乐": "from snack cabinet grab black pepsi coke and put it into the yellow desk with right hand",
}
```

AI agent 下发 `"乐事薯片"` 时，客户端查表得到对应 prompt，填入 obs 即可。

### 8. 多任务方案的闭环关系

这套配置的闭环是：

1. 数据读取目录：`/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm`
2. `norm_stats.json` 读取目录：`/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm`
3. 任务文本来源：`tasks.jsonl` 里的 3 条 prompt
4. 模型输入：3 路图像 + 7 维 state + 7 维 action
5. checkpoint 输出根目录：`/data2/chaijin/checkpoints`
6. 推理时 prompt 来源：客户端每次请求携带

只要这 6 个点保持一致，这套多任务训练和推理就是闭合可用的。

### 9. 多任务完整命令汇总

#### 合并数据集

```bash
cd /home/chaijin/openpi && source .venv/bin/activate
python examples/Xtrainer/merge_market_datasets.py
```

#### 计算 norm_stats

```bash
cd /home/chaijin/openpi && source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python scripts/compute_norm_stats.py --config-name xtrainer_3cam_market
```

#### smoke test

```bash
cd /home/chaijin/openpi && source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0 && export JAX_PLATFORMS=cuda && export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/train.py xtrainer_3cam_market --exp_name market_3task_smoke --batch-size 3 --num-train-steps 2000 --save-interval 500 --log-interval 10
```

#### 正式训练

```bash
cd /home/chaijin/openpi && source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1,2 && export JAX_PLATFORMS=cuda && export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/train.py xtrainer_3cam_market \
  --exp_name market_3task_run1 \
  --batch-size 6 --num-workers 6 --num-train-steps 100000 \
  --save-interval 5000 --keep-period 5000 --eval-interval 500 --eval-batches 20 --log-interval 20 \
  --lr-schedule.warmup-steps 2000 --lr-schedule.peak-lr 2.5e-5 --lr-schedule.decay-steps 100000 --lr-schedule.decay-lr 2.5e-6 \
  --max_to_keep 10
```

#### 启动服务端

```bash
cd /home/chaijin/openpi && source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python scripts/serve_policy.py --port 8000 policy:checkpoint --policy.config xtrainer_3cam_market --policy.dir /data2/chaijin/checkpoints/xtrainer_3cam_market/market_3task_run1/<step>
```

#### 推理（按需替换 prompt）

```bash
cd /home/chaijin/openpi && source .venv/bin/activate
python examples/Xtrainer/inference_xtrainer.py --host 127.0.0.1 --port 8000 --single-arm-right --prompt "<对应任务的 prompt>"
```

---

## 十、xtrainer_3cam_market_rightarm：全量数据训练（无验证集）

### 与 xtrainer_3cam_market 的区别

| 项目 | xtrainer_3cam_market | xtrainer_3cam_market_rightarm |
|---|---|---|
| `dataset_split` | `"train"` (95%) | `"all"` (100%) |
| `validation_ratio` | 0.05 | — |
| `val_data` | 有（5% 验证集） | 无 |
| `eval_interval` | 200 | — |

适合数据量较少、不想浪费任何一条数据用于验证时使用。

### 数据集

与 `xtrainer_3cam_market` 完全相同，使用已合并好的三任务数据集：
```
/data2/chaijin/lerobot_v2.1_data/market_3task_rightarm/
```

### 计算 norm_stats

norm_stats 与 `xtrainer_3cam_market` 共用同一份（数据集相同），无需重复计算。若尚未计算：

```bash
cd /home/chaijin/openpi && source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python scripts/compute_norm_stats.py --config-name xtrainer_3cam_market_rightarm
```

### smoke test

```bash
cd /home/chaijin/openpi && source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0 && export JAX_PLATFORMS=cuda && export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/train.py xtrainer_3cam_market_rightarm --exp_name market_alldata_smoke --batch-size 3 --num-train-steps 2000 --save-interval 500 --log-interval 10
```

### 正式训练

```bash
cd /home/chaijin/openpi && source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1,2 && export JAX_PLATFORMS=cuda && export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/train.py xtrainer_3cam_market_rightarm \
  --exp_name market_alldata_run1 \
  --batch-size 6 --num-workers 6 --num-train-steps 300000 \
  --save-interval 10000 --keep-period 10000 --log-interval 50 \
  --lr-schedule.warmup-steps 2000 --lr-schedule.peak-lr 2.5e-5 --lr-schedule.decay-steps 300000 --lr-schedule.decay-lr 2.5e-6 \
  --max_to_keep 20
```

> 注意：`CUDA_VISIBLE_DEVICES` 必须用**英文逗号**，中文逗号会导致 JAX 找不到 GPU。

### 启动服务端

```bash
cd /home/chaijin/openpi && source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config xtrainer_3cam_market_rightarm \
  --policy.dir /data2/chaijin/checkpoints/xtrainer_3cam_market_rightarm/market_alldata_run1/<step>
```

### 推理（按需替换 prompt）

```bash
cd /home/chaijin/openpi && source .venv/bin/activate
python examples/Xtrainer/inference_xtrainer.py --host 127.0.0.1 --port 8000 --single-arm-right --prompt "<对应任务的 prompt>"
```
