# MyAgent — 离线 AI Agent（qwen3.5-0.8b）

完全离线、纯 CPU 的极简 AI Agent，提供 **chat** 与 **RAG** 两项能力。推理后端可插拔：
默认 `pyllm`（常驻 Python worker 加载 GGUF，Go 经 stdio 行分隔 JSON 驱动，权重只加载一次），
部署可选 `llama`（进程内 llama.cpp，编译成单二进制、免 Python 运行时）。

## 原理

- **模型**：直接运行 `Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf`（约 503 MB，qwen3.5-0.8b
  去审查版），无需转换权重格式。
- **pyllm 后端**：Go 进程不嵌入 llama.cpp；worker 只用 `llama_cpp.Llama.create_completion`，
  不依赖 fastapi/uvicorn。模型加载约 32-56s，常驻进程把开销固定为一次性成本。
- **llama 后端**：llama.cpp 以静态库链入 Go（`-tags llama`），生成在进程内完成，产物为
  单二进制，无 Python、无外部进程；构建需 cmake + C/C++ 工具链（见编译）。

## 架构

```
cmd/agent            serve / chat / rag / version 子命令
internal/config      JSON 配置加载
internal/engine      Engine 接口 + PyLLM（嵌入 worker 脚本）+ Llama（CGO，-tags llama）
internal/chat        会话历史 + Qwen3 chat 模板渲染（不含分词与权重）
internal/agent       chat + RAG 回复循环
internal/rag         TF-IDF + 余弦相似度知识库（CJK 二元组分词）
internal/server      OpenAI 兼容 HTTP API + 知识库管理端点
scripts/             llama-cpp-python 环境准备 + 单二进制构建脚本
.github/workflows    双平台单二进制 CI 矩阵（ubuntu / windows）
data/models/         GGUF 权重与注册表 .registry.json
```

**数据流（pyllm）**：Go 写入一行 JSON 请求，worker 返回一行 JSON 响应。worker 先上报
`ready`，Go 才接受请求；单次失败不终止 worker。Go 侧渲染完整多轮历史，会话状态
始终由 Go 拥有。

```
Go -> {"model","n_ctx","n_batch","n_threads"}
worker -> {"ready":true,"load_seconds":55.9}
Go -> {"id":1,"prompt":"...","max_tokens":160,"temperature":0,"stop":["..."]}
worker -> {"id":1,"text":"...","gen_tokens":42,"seconds":31.2,"tokens_per_second":1.35}
```

## 编译

两种后端，按需选择。默认 `pyllm`（构建轻、开发用）；`llama` 出单二进制（部署用）。

**A. 单二进制（llama.cpp 进程内推理，推荐部署）**

前置：Go 1.25+、cmake、C/C++ 工具链（Windows 需 MinGW gcc/g++ 与 ninja 或
mingw32-make；llama.cpp 必须与 go build 使用同一工具链）。构建 llama.cpp 静态库
并链接，产物无需 Python。

```bash
./scripts/build_native.sh        # Linux/macOS → bin/myagent
# Windows（PowerShell）→ bin/myagent.exe
./scripts/build_windows.ps1
```

把 GGUF 模型编进二进制（运行时零外部 .gguf 文件）。模型须在 `data/models/`，
构建脚本会自动复制到 `internal/engine/models/` 并用 `-tags llama_embed` 嵌入；
也可显式 `./scripts/build_native.sh --embed-model`（Windows：
`.\scripts\build_windows.ps1 -EmbedModel`）。嵌入的模型是默认模型：
`myagent serve`/`myagent chat` 零参数零外部文件即用内置模型启动；
`--model model.gguf` 才改用外部模型。
注意 llama.cpp v1.1.0 只支持从文件加载，嵌入的模型会在启动时落临时文件再加载。

CI 已配置 `.github/workflows/build.yml`，在 ubuntu/windows 两平台各自原生产出单二进制产物。`config.json` 里把 `engine` 设为 `llama`。

发布：推送 `v*` 标签（如 `v0.3.0`）会触发同工作流的 `release` 作业；标签构建会先
从 Hugging Face 拉取内置 GGUF（`mradermacher/Huihui-Qwen3.5-0.8B-abliterated-GGUF`）
并嵌入，产物把两平台二进制发布为 GitHub Release（附件 `myagent` / `myagent.exe`）。
嵌入模型的二进制本身约 500MB，UPX 对其几乎不压缩，故标签构建跳过 UPX。

**B. Python worker（默认，开发/受限环境）**

前置：Go 1.25+、Python 3、cmake（构建 llama-cpp-python 用）。

```bash
./scripts/setup_pyllm.sh all     # 安装后端并构建 bin/myagent
go build -o bin/myagent ./cmd/agent
```

若 llama-cpp-python 装在隔离目录，在 `config.json` 里设置：

```json
"extra_dirs": ["data/pydeps"]
```

也可用环境变量 `PYTHONPATH` 指向已安装目录。

## 配置

`config.json` 关键字段：

| 字段 | 说明 |
|---|---|
| `data_dir` | 运行时数据目录（models、kb） |
| `listen_addr` | HTTP API 监听地址 |
| `engine` | 推理后端：`pyllm`（Python worker）或 `llama`（进程内 llama.cpp，需 `-tags llama`） |
| `engine_binary` | Python 解释器 |
| `model` | GGUF 权重文件名（相对 `data_dir/models`）；llama 构建有内置模型时忽略，内置模型为默认，仅 `--model` 或 pyllm 使用 |
| `extra_dirs` | 追加到 PYTHONPATH 的隔离目录 |
| `context_size` / `threads` / `max_tokens` / `temperature` | 上下文、线程、输出上限、采样温度 |
| `rag_enabled` / `rag_top_k` | RAG 开关与检索条数 |

## 使用教程

```bash
# 启动 HTTP API（默认 127.0.0.1:11434）
./bin/myagent serve -c config.json

# 交互式聊天（输入 exit 退出）
./bin/myagent chat -c config.json

# 知识库管理
./bin/myagent rag add --file notes.md --source notes   # 导入（--file - 读 stdin）
./bin/myagent rag search "查询文本"                     # 检索（--top-k N）
./bin/myagent rag list                                  # 统计分块数
```

### HTTP API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI 兼容对话，SSE 流式返回 |
| GET | `/v1/models` | 模型列表 |
| POST | `/v1/chat/reset` | 清空会话（可传 `system`） |
| POST | `/rag/add` | 导入知识（`text`/`source`/`chunk_size`） |
| POST | `/rag/search` | 检索（`query`/`top_k`） |
| GET | `/health` | 健康检查，含后端加载状态 |

## 性能参考

| 阶段 | 耗时 | 峰值内存 |
|---|---|---|
| 模型加载 | 55.9s | 666 MB（含 Go 进程） |
| 60 token 生成 | 58.8s | 同上 |

`threads` 保持 1：本环境 cgroup 配额 2 核，受限环境下多线程反而更慢。
