# MyAgent — 离线 AI Agent（qwen3.5-0.8b）

完全离线、纯 CPU 的极简 AI Agent，提供 **chat** 与 **RAG** 两项能力。模型内置于
单二进制：`myagent serve` / `myagent chat` 零参数、零外部文件即可启动。

## 原理

- **模型**：直接运行 `Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf`（约 503 MB，
  qwen3.5-0.8b 去审查版），无需转换权重格式。
- **推理**：llama.cpp v1.1.0 以静态库链入 Go，生成在进程内完成，产物为单二进制，
  无 Python、无外部进程。
- **模板**：Go 侧渲染 Qwen3 多轮对话模板（`<|im_start|>` 角色标记），会话历史与
  状态始终由 Go 拥有。

## 架构

```
cmd/agent            serve / chat / rag / version 子命令
internal/config      JSON 配置加载
internal/engine      Engine 接口 + 进程内推理后端（CGO 静态链接 llama.cpp）
internal/chat        会话历史 + Qwen3 chat 模板渲染（不含分词与权重）
internal/agent       chat + RAG 回复循环
internal/rag         TF-IDF + 余弦相似度知识库（CJK 二元组分词）
internal/server      OpenAI 兼容 HTTP API + 知识库管理端点
scripts/             单二进制构建脚本（Linux/macOS、Windows）
.github/workflows    双平台单二进制 CI 矩阵（ubuntu / windows）
data/models/         GGUF 权重与注册表 .registry.json
```

**生成流程**：Go 渲染完整多轮模板后，按 `n_batch` 分块预填充
（`llama_batch_ext` 一次只容纳一个 batch 的 token），最后一个 prompt token
开启输出位以取回 logits，随后逐 token 解码，直到 stop 标记或 `max_tokens`。

## 编译

前置：Go 1.25+、cmake、C/C++ 工具链（Windows 需 MinGW gcc/g++ 与 ninja 或
mingw32-make；llama.cpp 必须与 go build 使用同一工具链）。

```bash
./scripts/build_native.sh        # Linux/macOS → bin/myagent
# Windows（PowerShell）→ bin/myagent.exe
./scripts/build_windows.ps1
```

构建脚本会把 `data/models/` 下的 GGUF 复制到 `internal/engine/models/` 并嵌入
二进制（`llama_embed`）；没有模型文件时也能构建，但需运行时用 `--model` 指定。
嵌入的模型即默认模型：`myagent serve` / `myagent chat` 零参数零外部文件即用
内置模型启动，`--model model.gguf` 才改用外部模型。也可显式
`./scripts/build_native.sh --embed-model`（Windows：
`.\scripts\build_windows.ps1 -EmbedModel`）。

注意 llama.cpp v1.1.0 只支持从文件加载，嵌入的模型会在启动时落临时文件再加载。

CI 已配置 `.github/workflows/build.yml`，在 ubuntu/windows 两平台各自原生产出
单二进制产物。发布：推送 `v*` 标签（如 `v0.4.0`）会触发同工作流的 `release`
作业；标签构建会先从 Hugging Face 拉取内置 GGUF
（`mradermacher/Huihui-Qwen3.5-0.8B-abliterated-GGUF`）并嵌入，产物把两平台
二进制发布为 GitHub Release（附件 `myagent` / `myagent.exe`）。嵌入模型的二进制
本身约 500MB，UPX 对其几乎不压缩，故标签构建跳过 UPX。

## 配置

`config.json` 关键字段：

| 字段 | 说明 |
|---|---|
| `data_dir` | 运行时数据目录（models、kb） |
| `listen_addr` | HTTP API 监听地址 |
| `model` | 外部 GGUF 权重文件名（相对 `data_dir/models`）；有内置模型时，仅在 `--model` 显式指定才使用 |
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

### 交互式聊天命令

`chat` 会话内可输入斜杠命令，无需重启即可调整生成参数；命令不会发给模型，仅对
会话生效。输入 `/help` 查看当前可用命令。

| 命令 | 说明 |
|---|---|
| `/think` 或 `/think on` | 开启思考模式（默认开启） |
| `/think off` 或 `/no_think` | 关闭思考模式，模型不再生成推理块 |
| `/maxtok N` | 设置每轮生成 token 上限（`N >= 1`） |
| `/clear` | 清空会话上下文，开始新话题（保留系统提示与设置） |
| `/help` | 列出可用命令 |
| `exit` 或 `quit` | 退出聊天 |

思考开关通过 Qwen3 软开关（`/think`、`/no_think`）注入当前用户轮，模型按最新
指令在后续回合中切换推理行为；`/maxtok` 覆盖 `config.json` 的 `max_tokens`，
两者都只影响后续回合，不回溯历史。

推理块只在显示时流式呈现，不写入会话历史（`/clear` 清空历史）：小模型在
`context_size=1024` 的短窗口里若被灰色推理文本填满，多轮时容易复述前几轮的答案。
因此历史只保留最终回答，思考文本不进下一轮上下文。

### HTTP API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI 兼容对话，SSE 流式返回 |
| GET | `/v1/models` | 模型列表 |
| POST | `/v1/chat/reset` | 清空会话（可传 `system`） |
| POST | `/rag/add` | 导入知识（`text`/`source`/`chunk_size`） |
| POST | `/rag/search` | 检索（`query`/`top_k`） |
| GET | `/health` | 健康检查，含后端加载状态 |

## 调优

`threads` 建议保持 1：本环境 cgroup 配额 2 核，受限环境下多线程反而更慢。
