# 本地 RAG 与 GPU 显存管理服务

这是一个基于 Docker 的本地实验项目，组合了轻量文档检索、微型语言模型、GPU 显存动态占用和状态日志。服务在同一个 Python 进程中运行：模型权重常驻 GPU 显存，问答推理使用 CPU；一个后台线程负责申请、释放和自动补占显存。

> **定位**：本项目用于验证服务接口、容器运行和显存管理，并非生产级问答系统。默认使用的 `sshleifer/tiny-gpt2` 是极小的测试模型，回答经常不准确或重复，不适合真实业务、中文问答或对回答质量有要求的场景。
>
> **默认行为**：服务启动和自动补占时会尝试保留至少 1024 MiB（1 GiB）空闲显存，再申请其余可分配显存。可选的自动补占开启后，会大约每 5 秒检查一次。这可能导致同一 GPU 上其他进程的后续显存申请失败。请先确认 GPU 使用安排。

## 功能概览

- **文档导入与检索**：通过 HTTP API 导入文本，将其分段，并使用词项匹配检索相关片段。
- **问答接口**：找到相关片段后，将片段和问题交给 tiny-GPT-2，在 CPU 上生成文本并返回检索来源。
- **显存动态管理**：使用 CUDA Runtime 分块申请显存；支持查看、手动设置占用量及恢复自动补占。
- **自动补占**：启动时先填充一次并尝试保留 1 GiB 空闲；默认关闭后续补占，可随时启用或停用。开启后约每 5 秒检查一次空闲显存。
- **状态日志**：每约 5 分钟写入一条真实的服务状态和已索引文档段数，单个日志约 64 KiB 后轮换。
- **容器自启动**：使用 Docker 的 `unless-stopped` 重启策略；是否随开机启动还取决于 Docker daemon 是否启用。
- **无定时问答**：服务不会周期性调用模型；只有收到 `/ask` 请求且检索到相关文档时才执行生成。

## 工作原理

```text
客户端（仅本机）
    │ HTTP :18764
    ▼
Docker 容器 / 单个 Python 服务进程
    ├── HTTP API：导入、检索、问答、健康状态
    ├── 文档索引：data/documents.json
    ├── 模型：GPU 保留一份权重；CPU 保留一份用于推理
    ├── 显存线程：CUDA 分配、释放和周期补占
    └── 日志线程：data/progress.log
```

### 文档检索与生成

1. `/add` 接收文档名和文本，以 **800 个字符**为一段、**700 个字符**为步长切分；相邻片段因此重叠 100 个字符。
2. 文档以 JSON 写入 `data/documents.json`。再次导入相同 `name` 会替换该名称之前的片段。
3. `/search` 按英文字词、中文单字和中文双字词做词项匹配，并基于词频和文档频率计算分数。这是轻量关键词检索，**不是向量检索**。
4. `/ask` 将检索到的内容和问题拼成提示词，通过 CPU 上的 tiny-GPT-2 生成最多 40 个新 token，同时返回原始检索片段。
5. 没有匹配内容时返回空 `results`，不会调用模型。模型不具备可靠的指令遵循、引用或事实核验能力。

该实现将文档内容当作普通文本拼进提示词，无法可靠抵御提示注入；不适合处理不可信文档或敏感业务。

### GPU 显存管理

- 服务使用 CUDA Runtime 的 `cudaMalloc` 和 `cudaFree`，默认最大按 **256 MiB** 分块；填充末尾使用更小的分块。
- 启动先把一份模型权重加载至 GPU，然后创建显存管理线程，尝试在保留 1 GiB 空闲显存的情况下占用一次其余显存。问答使用另一份 CPU 模型，不运行 GPU 推理。
- `set N` 将占位块目标设为 `N` MiB，**同时暂停自动补占**。此值不包含模型权重和 CUDA 上下文。
- `auto on` 开启后续自动补占，大约每 5 秒检查；`auto off` 停止补占但不释放现有显存。
- `fill` 立即尝试在保留 1 GiB 空闲显存的情况下填充，并开启自动补占。
- `set 0` 只释放占位块并暂停自动补占；模型权重和 CUDA 上下文仍在，容器仍占用少量显存。
- 停止容器后，进程退出，驱动回收其显存。显存分配失败时可能只达到部分目标，需查看命令结果中的 `reserved_mib` 和错误信息。

1 GiB 缓冲区只约束本服务的首次填充和自动补占：其他进程随时可能消耗这部分空闲显存，查询与分配之间也存在竞争；当空闲量随后低于 1 GiB 时，本服务不会自动释放已持有的显存。手动 `set` 按指定目标分配，不受这个缓冲区保护。它不能保证训练不会因显存不足而失败。

显存占位不能直接转交给另一个进程。释放和新进程申请之间存在竞争，无法保证 GPU 独占；其他进程仍可能使用剩余显存及 GPU 计算资源。已占用的显存也可能导致正在运行的任务后续扩容失败。CUDA 上下文初始化、模型权重传输和显存操作仍会产生设备活动，不能将其描述为完全不访问 GPU。

## 环境要求

- Linux 主机及 NVIDIA GPU。
- 已安装可正常工作的 NVIDIA 驱动，`nvidia-smi` 能访问目标 GPU。
- Docker Engine、Docker Compose 插件和 NVIDIA Container Toolkit；Docker 必须能通过 GPU 设备请求访问 NVIDIA GPU。
- 足够的磁盘空间：微型模型文件约 3.8 MB，但 CUDA 和 PyTorch 使镜像达到数 GB；具体大小取决于镜像层和 Docker 环境。Docker 镜像占用 Docker 数据目录所在磁盘。
- 足够的系统内存；服务分别保留 CPU 与 GPU 模型实例，并依赖 PyTorch。

验证环境：

```bash
nvidia-smi
docker --version
docker compose version
docker info --format '{{.DockerRootDir}}'
```

若当前用户没有 Docker 权限，下列 `docker` 命令可由具有相应权限的用户执行，或根据本机配置在命令前加 `sudo`。Docker daemon 访问权限相当于很高的系统权限。

## 项目结构

```text
.
├── Dockerfile                  # CUDA 基础镜像、Python 与依赖安装
├── compose.yaml                # GPU、端口、持久化目录和重启策略
├── rag_server.py               # HTTP 服务、模型加载、后台线程
├── rag.py                      # 分词、文档索引与检索实现
├── gpu-memory-service.py       # CUDA 显存管理和命令行客户端
├── download_model.py           # 下载固定版本的模型文件
├── .gitignore / .dockerignore  # 排除运行时数据
└── data/                       # 运行时文档索引和状态日志
```

`rag.py` 也包含一个独立命令行模式，它默认使用脚本目录下的索引，并且 `ask` 需要外部兼容接口；它与容器 HTTP 服务使用的 `/data/documents.json`、本地 CPU 模型并非同一调用路径。正常使用推荐下面的 HTTP API。

## 构建与启动

在项目根目录执行：

```bash
# 下载模型到本地构建目录（不会提交到 Git）
python3 download_model.py

# 构建镜像。需要访问 Docker 基础镜像和 Python 包源。
docker compose build

# 启动。默认尝试保留 1 GiB 空闲显存并填充其余显存，但不会持续自动补占。
docker compose up -d

# 查看容器和服务状态
docker compose ps
curl http://127.0.0.1:18764/health
```

当前 Dockerfile 使用 NVIDIA CUDA 12.4.1 Runtime、Ubuntu 22.04、PyTorch 2.6.0（CUDA 12.4）和 Transformers 4.51.3。模型文件从 Hugging Face 的 `sshleifer/tiny-gpt2` 固定版本 `5f91d94bd9cd7190a9f3216ff93cd1dd95f2c7be` 通过 `python3 download_model.py` 下载至构建上下文；仓库不包含模型权重。构建依赖外部软件源的可用性；请结合本机驱动检查兼容性。

服务启动需要先初始化模型及 CUDA；启动后短时间内健康接口可能尚不可用。确认 GPU 容器运行时是否正常，可查看 Docker 日志：

```bash
docker logs --tail 100 local-rag-gpu
```

Compose 默认将容器 8000 端口映射到宿主机 `127.0.0.1:18764`，并将当前项目的 `data/` 挂载到容器 `/data`。HTTP API **没有认证**，请保持仅本机访问，不要直接暴露到公网或不受信任的网络。

## 启动、停止与自启动

以下命令可在任意目录执行：

```bash
# 启动已创建的容器
docker start local-rag-gpu

# 停止容器；最多等待 25 秒后强制终止
docker stop -t 25 local-rag-gpu

# 查看容器状态
docker ps -a --filter name=local-rag-gpu

# 查看 GPU 进程和显存
nvidia-smi
```

也可在项目目录使用 `docker compose up -d`、`docker compose stop` 和 `docker compose ps`。`docker compose down` 会移除容器和项目网络；绑定挂载的 `data/` 目录仍在，但执行前请确认具体 Compose 配置。

`restart: unless-stopped` 表示容器异常退出后 Docker 会尝试重启；Docker daemon 随系统启动时也会恢复之前未手动停止的容器。**手动停止后不会自动拉起**，需手动启动。服务重启后默认先填充一次并尝试保留 1 GiB 空闲，然后保持自动补占关闭；运行时开关和手动目标不会持久化。如需启动后自动补占，可在 Compose 的环境中设置 `GPU_AUTO_FILL=on`（例如 `GPU_AUTO_FILL=on docker compose up -d`，重建容器时生效）。

停止时模型与占位显存都会释放。重新启动时模型和显存会重新申请，可能与其他进程竞争；重启也可能有短暂服务中断。

## 显存控制

容器运行后，在宿主机执行：

```bash
# 显示占位、全卡空闲量与自动补占状态
docker exec local-rag-gpu python3 /app/gpu-memory-service.py status

# 将占位块目标设为 8192 MiB（8 GiB），同时暂停自动补占
docker exec local-rag-gpu python3 /app/gpu-memory-service.py set 8192

# 释放全部占位块，同时暂停自动补占
docker exec local-rag-gpu python3 /app/gpu-memory-service.py set 0

# 开启自动补占（下一次周期检查时申请空闲显存）
docker exec local-rag-gpu python3 /app/gpu-memory-service.py auto on

# 关闭自动补占（保留当前占用）
docker exec local-rag-gpu python3 /app/gpu-memory-service.py auto off

# 立即填充，但尝试保留 1 GiB 空闲显存，并开启自动补占
docker exec local-rag-gpu python3 /app/gpu-memory-service.py fill
```

典型状态：

```json
{"ok": true, "auto_fill": true, "reserved_mib": 8192, "free_mib": 1024, "total_mib": 24000}
```

- `reserved_mib`：显存管理线程持有的分配块总量，不含模型和上下文。
- `free_mib`：查询当时设备上全部进程共享的空闲显存；可能随其他进程变化。
- `total_mib`：CUDA 返回的设备总显存，可能与 `nvidia-smi` 显示略有不同。
- `auto_fill`：是否启用自动补占。

调整显存时，服务可能先释放整个末尾分块再申请较小剩余块；并发进程可能在窗口内抢先分配。不要假设设置目标后一定获得精确大小，也不要假设 GPU 空闲量为稳定值。

`gpu-memory-service.py stop` 会停止容器内的显存工作线程；由于主程序将该线程退出视为故障，进程会退出，Docker 可能按策略重启容器并再次填充显存。**正常停机请使用 `docker stop` 或 `docker compose stop`。**

## HTTP API

默认基址：`http://127.0.0.1:18764`。POST 请求为 UTF-8 JSON，请求体上限为 1 MiB。

### 健康检查

```bash
curl http://127.0.0.1:18764/health
```

返回服务状态、模型名称、模型设备、索引片段数及显存管理状态。这里的 `device` 表示常驻模型权重所在设备；**问答推理使用 CPU**。

### 导入文档

```bash
curl -X POST http://127.0.0.1:18764/add \
  -H 'Content-Type: application/json' \
  -d '{"name":"example.txt","text":"RAG 检索文档片段后，使用语言模型生成回答。"}'
```

也可从 UTF-8 文本或 Markdown 文件读取内容，避免手写 JSON 转义：

```bash
python3 - /path/to/document.md <<'PY'
import json, pathlib, sys, urllib.request
path = pathlib.Path(sys.argv[1])
data = json.dumps({'name': path.name, 'text': path.read_text(encoding='utf-8')}, ensure_ascii=False).encode()
request = urllib.request.Request('http://127.0.0.1:18764/add', data=data, headers={'Content-Type':'application/json'})
with urllib.request.urlopen(request) as response:
    print(response.read().decode())
PY
```

`name` 不超过 200 字符；`text` 不得为空。当前接口不直接解析 PDF、Word 等二进制格式。导入后数据是明文，保存在 `data/documents.json`。

### 检索

```bash
curl -X POST http://127.0.0.1:18764/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"RAG 如何生成回答？","top":3}'
```

`query` 为非空字符串；`top` 为 1–10 的整数，默认 3。响应中的 `results` 包含来源、段号、文本和匹配分数；无匹配时为空列表。

### 问答

```bash
curl -X POST http://127.0.0.1:18764/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"RAG 如何生成回答？","top":3}'
```

检索到片段时，响应包含 `answer`、`results` 和 `model`；未匹配时返回空 `results`。tiny-GPT-2 的生成结果可能毫无意义，不能当作可靠答案或使用结果质量判断检索质量。请求处理使用 CPU，设置了单线程推理，并尝试降低请求线程优先级；并发生成由锁串行化。

## 日志和数据持久化

```bash
# 本地状态日志，约每 5 分钟一条
tail -f data/progress.log

# 容器启动、HTTP 请求和错误日志
docker logs -f local-rag-gpu
```

日志时间戳为 UTC。`progress.log` 大约达到 64 KiB 时轮换成 `progress.log.1`，下一次轮换会覆盖旧的轮换文件。程序仅在成功读取索引后写入状态；磁盘不可写等异常会输出到容器日志。日志写入周期不是精确的实时调度保证，容器重启会重置计时。

`data/` 是绑定挂载目录，索引和状态日志在容器重建后保留。容器默认以 root 运行，写入的文件可能归 root 所有；删除或编辑时需使用合适权限。日志中没有显存字段，但健康检查、源代码和 GPU 监控仍能显示真实的显存管理行为。

## 配置和维护

- **端口**：在 `compose.yaml` 的 `ports` 中调整宿主机端口；建议保持绑定 `127.0.0.1`。
- **GPU**：Compose 请求 1 个 NVIDIA GPU；容器内程序使用 CUDA 设备 0。多卡机器应结合容器运行时显式配置期望的设备，并实际验证映射。
- **持久化目录**：调整 `compose.yaml` 的 `volumes`；确保容器可读写该目录。
- **模型**：镜像中的 `/app/tiny-gpt2/` 由构建前下载的上游固定版本文件复制而来。更换模型需要兼容当前 tokenizer、生成代码、依赖、上下文长度以及 CPU/GPU 内存预算，不能只改目录名而假设兼容。
- **日志周期与显存检查周期**：分别位于 `rag_server.py` 和 `gpu-memory-service.py` 的后台循环中，修改后需重新构建并重建容器。
- **资源限制**：当前 Compose 不设置 CPU 或内存上限。虽然默认不执行定时推理，启动模型、处理外部请求以及读写数据仍会消耗 CPU、内存与磁盘 I/O。

修改代码或 Dockerfile 后：

```bash
docker compose build
docker compose up -d
```

重建/重启会释放再重新申请显存，可能影响其他进程，请选择合适的维护窗口。

## 故障排查

| 现象 | 排查方向 |
| --- | --- |
| 无法连接 Docker daemon | 检查 Docker 服务是否运行，以及当前用户是否有访问权限。 |
| 容器无法访问 GPU | 检查 `nvidia-smi`、驱动和 NVIDIA Container Toolkit，查看 `docker logs`。 |
| 健康接口不可达 | 查看容器状态与日志；模型/CUDA 初始化可能尚未完成；确认端口绑定和冲突。 |
| 启动后没有足够显存 | 其他进程可能已占用显存；模型加载失败会使容器退出或重启。先协调 GPU 使用，再启动服务。 |
| `set` 未达到目标 | 查看返回错误和 `reserved_mib`；显存可用量、碎片和并发分配都可能影响结果。 |
| `set 0` 后仍有显存使用 | GPU 模型权重及 CUDA 上下文仍在；需停止容器才能释放该进程全部显存。 |
| 自动补占未恢复 | `set` 会关闭自动模式；执行 `auto on` 等待下一次检查，或执行 `fill` 立即补占，再用 `status` 检查 `auto_fill`。 |
| `/ask` 无回答 | 检查是否导入文档、`/search` 是否返回匹配；微型模型生成的文本也可能无意义。 |
| 状态日志未更新 | 检查容器和日志线程错误、`data/` 挂载、文件权限及磁盘空间。 |

## 上传到 GitHub 前

- 不要提交 `data/documents.json`、状态日志、私有文档、密钥或实际业务数据；这些文件可能包含本机内容。建议通过 `.gitignore` 和 `.dockerignore` 排除运行时数据，上传前自行检查实际差异和 Docker 构建上下文。
- 模型文件不提交到仓库，构建前通过 `python3 download_model.py` 从上游下载；使用前请自行核实上游模型的许可及适用条件。
- 移除不适合公开的本机路径、内部地址和凭据。当前服务没有认证，不应默认对公网开放。
- 当前镜像包含 NVIDIA CUDA 组件；使用和分发时应遵守对应组件的许可证。

## 当前实现的边界

本项目提供的是实验性组合：微型模型与关键词检索用于演示接口，CUDA 显存管理用于控制占位。它不提供 GPU 访问控制、任务调度、显存配额隔离、模型质量保障、用户认证或生产级数据安全。共享 GPU 场景下，应由管理员结合权限管理和作业调度解决资源协调问题。
