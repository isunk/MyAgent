# MyAgent — 离线 AI Agent（llama-cpp-python + qwen3.5-0.8b 路线）

完全离线、纯 CPU 的极简 AI Agent。本分支只实现两项能力：**chat** 与 **rag**。

推理不在 Go 进程内完成：一个常驻 Python worker 加载 GGUF 权重，Go 侧通过 stdio
用行分隔 JSON 驱动它。模型只加载一次，多轮对话复用同一份已加载的权重。

## 为什么是这条路线

- **模型选择**：直接运行 `qwen3.5-0.8b-q4_k_m.gguf`（532 MB），无需转换权重格式。
- **零 CGO**：不再在 Go 里嵌入 llama.cpp，因此不需要 cmake 静态库、不触发
  repack 大内存阶段，构建链只依赖 Go 与 Python。
- **权重只载入一次**：按实测加载约 32-56s，若每轮重启解释器会把这笔开销乘以
  轮数。常驻 worker 把这笔开销固定为一次性成本。
- **依赖最小**：worker 只用 `llama_cpp.Llama` 的 `create_completion`，无需
  fastapi/uvicorn 这类 server 依赖，也不监听端口。

## 架构

```
cmd/agent            serve / chat / rag 子命令
internal/engine      可插拔推理后端接口 + PyLLM 实现 + 内嵌 worker 脚本
internal/chat        会话历史 + Qwen3 chat 模板渲染（不含分词与权重）
internal/agent       chat + RAG 回复循环
internal/rag         TF-IDF + 余弦相似度知识库（CJK 二元组分词）
internal/server      OpenAI 兼容 HTTP API + 知识库管理端点
internal/config      JSON 配置
scripts/             llama-cpp-python 环境准备脚本
```

协议：Go 写入一行 JSON 请求，worker 返回一行 JSON 响应；worker 先报告
`ready`，Go 才接受请求。请求失败不会终止 worker。

```
Go -> {"ready 配置}                 # model / n_ctx / n_batch / n_threads
worker -> {"ready":true,"load_seconds":55.9}
Go -> {"id":1,"prompt":"...","max_tokens":160,"temperature":0,"stop":[...]}
worker -> {"id":1,"text":"...","gen_tokens":42,"seconds":31.2,"tokens_per_second":1.35}
```

Go 侧渲染完整多轮历史，会话状态始终由 Go 拥有。

## 快速开始

```bash
# 1. 准备 Python 推理后端
./scripts/setup_pyllm.sh all

# 2. 构建并启动 HTTP 服务
go build -o bin/myagent ./cmd/agent
./bin/myagent serve -c config.json

# 3. 交互式聊天
./bin/myagent chat -c config.json

# 4. 知识库管理
./bin/myagent rag add --file notes.md --source notes
./bin/myagent rag search "查询文本"
./bin/myagent rag list
```

若 llama-cpp-python 装在隔离目录，在 `config.json` 里设置：

```json
"extra_dirs": ["data/pydeps"]
```

也可直接用环境变量 `PYTHONPATH` 指向已安装的目录。

## HTTP API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI 兼容对话，SSE 流式返回 |
| GET  | `/v1/models` | 模型列表 |
| POST | `/v1/chat/reset` | 清空会话（可传 `system`） |
| POST | `/rag/add` | 导入知识（`text`/`source`/`chunk_size`） |
| POST | `/rag/search` | 检索（`query`/`top_k`） |
| GET  | `/health` | 健康检查，含后端加载状态 |

## 实测数据（本环境）

| 阶段 | 耗时 | 峰值内存 |
|---|---|---|
| 模型加载 | 55.9s | 666 MB（含 Go 进程） |
| 60 token 生成 | 58.8s | 同上 |

内存被虚拟化 balloon 占用约 6.3 GB，可用约 200-400 MB 且波动。
`threads` 保持 1：cgroup 配额 2 核，且受限环境下多线程反而更慢。

## 构建

```bash
go build -o bin/myagent ./cmd/agent
```
