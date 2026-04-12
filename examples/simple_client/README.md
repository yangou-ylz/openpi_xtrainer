# Simple Client（简单客户端）

一个最小化的客户端，用于向服务器发送观测数据并打印推理速率。

您可以通过 `--env` 参数指定运行时环境。可以通过运行以下命令查看可用选项：

```bash
uv run examples/simple_client/main.py --help
```

## 使用 Docker 运行

```bash
export SERVER_ARGS="--env ALOHA_SIM"
docker compose -f examples/simple_client/compose.yml up --build
```

## 不使用 Docker 运行

终端窗口 1：

```bash
uv run examples/simple_client/main.py --env DROID
```

终端窗口 2：

```bash
uv run scripts/serve_policy.py --env DROID
```