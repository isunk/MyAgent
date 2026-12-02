# MyAgent

**MyAgent** 是一个完全离线的 AI Agent，以单个可执行文件发布。它内置了对 Qwen2/Qwen3 GGUF 模型的支持（默认指引 Qwen3-0.8B），提供聊天、工具调用、长期记忆、RAG 知识检索、模型下载与切换、流式输出以及 OpenAI 兼容 API。纯 CPU 运行，无需外部运行时、数据库或网络服务。

## 特性

- **单文件可执行**：Go 编译，嵌入 llama.cpp（CGO 静态链接）作为原生推理引擎，单一可执行文件，跨平台（Linux/macOS/Windows）。
- **内置 Qwen 模型支持**：llama.cpp 原生前向推理（GGUF/Qwen2/Qwen3/Qwen3.5），另保留自研纯 Go 解析/分词作为参考实现。
- **工具调用**：本地文件搜索/读取、长期记忆、知识库检索，全部离线。
- **长期记忆**：JSONL 文件存储，支持增删改查与标签搜索。
- **RAG 知识库**：TF-IDF 余弦检索，零外部依赖。
- **模型管理**：从 Hugging Face 下载 GGUF、注册、列出、切换激活模型。
- **流式输出**：OpenAI 兼容 `/v1/chat/completions` 支持 SSE 流式。
- **内嵌 Web UI**：`go:embed` 单文件前端，随二进制分发。

## 快速开始

### 1. 构建

llama.cpp 静态库（libllama.a、libggml*.a）需先构建于本地（CMake，`-DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON`），并确保安装了 cmake、gcc/g++、OpenMP。然后：

```bash
CGO_ENABLED=1 go build -o myagent ./cmd/agent
```

### 2. 下载模型

内置引导指向 Qwen3-0.8B。使用 `download` 命令获取 GGUF 模型：

```bash
./myagent download \
  --name qwen3-0.8b-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen3-0.8B-GGUF/resolve/main/qwen3-0.8b-Q4_K_M.gguf
```

### 3. 启动服务

```bash
./myagent serve --addr 0.0.0.0:11434
```

然后访问 `http://localhost:11434` 打开 Web UI，或直接调用 API。

### 4. 命令行聊天

```bash
./myagent chat --model data/models/qwen3-0.8b-q4_k_m.gguf
```

## CLI 命令

```
myagent serve    [-c config.json] [--addr :11434]     启动 HTTP API + Web UI
myagent chat     [-c config.json] [--model <gguf>]    交互式命令行聊天
myagent download [--name x.gguf] <url>               下载 GGUF 模型
myagent models   [-c config.json]                     列出已注册模型
myagent info     <model.gguf>                         查看 GGUF 模型元信息
```

## 配置

默认加载 `config.json`（JSON 格式，可用 `-c` 指定）。缺省字段自动使用默认值。

```json
{
  "data_dir": "data",
  "model": "",
  "listen_addr": "127.0.0.1:11434",
  "context_size": 2048,
  "threads": 0,
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": 40,
  "max_tokens": 512,
  "workspace": ".",
  "rag_enabled": true,
  "memory_enabled": true,
  "tools_enabled": true,
  "allow_download": true,
  "web_ui": true
}
```

| 字段 | 说明 |
|------|------|
| `data_dir` | 运行时数据目录（models/memory/kb/sessions） |
| `model` | GGUF 路径或已注册模型名 |
| `listen_addr` | HTTP 监听地址 |
| `context_size` | KV cache 长度（tokens） |
| `threads` | 推理工作线程数，0=自动 |
| `temperature` / `top_p` / `top_k` | 采样参数 |
| `max_tokens` | 单次最大生成 token 数 |
| `workspace` | 工具允许搜索/读取的工作区目录 |
| `rag_enabled` / `memory_enabled` / `tools_enabled` | 功能开关 |
| `allow_download` | 是否允许模型下载 |
| `web_ui` | 是否内嵌 Web UI |

## HTTP API

### OpenAI 兼容

```
POST /v1/chat/completions
```

请求体：

```json
{
  "model": "qwen3-0.8b",
  "messages": [
    {"role": "system", "content": "你是助手"},
    {"role": "user", "content": "你好"}
  ],
  "stream": true,
  "temperature": 0.7
}
```

`stream: true` 时返回 SSE 流式响应（`chat.completion.chunk`）。

### 自定义端点

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查与模型状态 |
| GET | `/api/models` | 模型列表 |
| POST | `/api/download` | 下载模型 |
| POST | `/api/switch` | 切换激活模型 |
| GET | `/api/catalog` | 可用模型目录 |
| GET/POST/DELETE | `/api/memory` | 长期记忆 |
| GET/POST | `/api/kb` | 知识库检索/入库 |
| GET | `/api/status` | 运行时状态 |

## 架构

```
cmd/agent               CLI 入口
internal/gguf           GGUF 解析 + 量化去量化内核
internal/llm            BPE 分词、模型加载、前向推理、采样、生成
internal/chat           会话管理与 Qwen 聊天模板
internal/agent          工具调用循环（Agent 核心）
internal/tools          工具注册与执行（文件/记忆/知识库）
internal/memory         长期记忆（JSONL）
internal/rag            RAG 知识库（TF-IDF）
internal/modelreg       模型注册/下载/切换
internal/server         HTTP API（OpenAI 兼容 + 自定义）
internal/server/webui   内嵌前端
```

推理为单线程、互斥锁保护，面向低内存场景；KV cache 一次性预分配。

## 数据目录

```
data/
  models/     GGUF 模型文件
  memory/     长期记忆 JSONL
  kb/         知识库 JSON
  sessions/   会话记录（预留）
```

## 从源码构建与交叉编译

```bash
CGO_ENABLED=0 GOOS=linux   GOARCH=amd64 go build -o myagent-linux   ./cmd/agent
CGO_ENABLED=0 GOOS=darwin  GOARCH=amd64 go build -o myagent-darwin  ./cmd/agent
CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -o myagent.exe     ./cmd/agent
```

## 测试

```bash
go test ./...
```
