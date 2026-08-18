# Campus Knowledge QA

一个面向校园服务场景的可解释知识问答与安全 Agent 项目。项目以 1,200 条合成演示知识为语料，通过 LangChain 标准组件和 LangGraph 状态图组织混合 RAG、风险判断、受控大模型兜底、白名单工具与人工确认流程，并提供 FastAPI、Web UI、离线评测、Docker 和 CI。

> 仓库中的知识、规则和评测集均为合成演示数据，不代表任何学校的真实制度或官方通知。

## 项目亮点

- **LangChain 强依赖**：检索器继承 `BaseRetriever`，Agent 能力封装为 `StructuredTool`，DeepSeek 通过 `ChatDeepSeek` 接入。
- **可执行 LangGraph 工作流**：每个请求均经过 `StateGraph`，覆盖风险短路、工具路由、RAG、Coverage Gate、回答策略和 Human-in-the-loop 中断/恢复。
- **可评测混合 RAG**：BM25 + `BAAI/bge-small-zh-v1.5` + Reciprocal Rank Fusion，提供普通集、困难集、权重搜索和确定性回归报告。
- **安全优先**：本地规则与可选 LLM 风险复核取更严格结果；高风险请求不能被模型放宽，也不会泄露检索来源。
- **受控 LLM 兜底**：只处理低风险闲聊和知识库未覆盖的通用问题，异常时回退到确定性策略。
- **工程化交付**：FastAPI、原生 Web UI、Prometheus 指标、覆盖率门禁、并发压测、CPU-only Docker 与 GitHub Actions。

## 系统架构

```mermaid
flowchart TD
    A[用户问题] --> B[Query Risk Guard]
    B -->|高风险| C[拒答 / 应急引导 / 人工转接]
    B -->|允许| D{只读 Tool Agent}
    D -->|工具意图| E[统计 / 分类概览 / 质量报告 / 工单预览]
    D -->|普通问答| F[Query Normalize]
    F --> G1[BM25 稀疏检索]
    F --> G2[BGE 稠密检索]
    G1 --> H[调优固定 RRF / 可选 Query Profile]
    G2 --> H
    H --> I[Knowledge Policy]
    I --> J[Coverage Gate]
    J -->|可信命中| K[知识库答案]
    J -->|相关但不足| L[相关参考]
    J -->|未覆盖且低风险| M[受控 LLM 通用建议]
    B -->|简单闲聊| N[受控 LLM 闲聊]
```

上图保留业务视角。实际运行时由下面的 LangGraph 节点执行：

```mermaid
flowchart TD
    A[initialize] --> B[risk_guard]
    B -->|blocked| C[risk_response]
    B -->|allowed| D[tool_router]
    D -->|allowlisted tool| E[tool_execute]
    D -->|QA| F[retrieve]
    E -->|write preview| G[human_review interrupt]
    E -->|read only| K[finish]
    G -->|approve / reject| K
    F --> H[coverage_gate]
    H --> I[response_policy]
    C --> K
    I --> K
```

### LangChain 与 LangGraph

核心链路直接依赖以下运行时抽象：

- `CampusKnowledgeRetriever(BaseRetriever)` 将 BM25/BGE/RRF 候选转换为 LangChain `Document`，并在 metadata 中保留策略字段、分数、排名和来源。
- 六个 Agent 能力以 `StructuredTool` 注册：知识统计、知识版本、分类列表、分类摘要、维护报告和人工工单预览。
- `StateGraph` 负责条件边、状态传递和节点轨迹；普通请求使用无持久化图，只有可能进入人工确认的请求才启用 checkpointer，减少高频 RAG 的序列化开销。
- 工单预览在 `human_review` 节点通过 `interrupt()` 暂停，由 `/resume` 接口使用 `Command(resume=...)` 恢复。演示实现永远不执行真实写操作。
- LLM 风险复核和回答兜底通过 `ChatDeepSeek` 的结构化 JSON 模式调用，并保留依赖注入入口用于确定性测试。

### RAG 与回答策略

BM25 对专有名词、编号和精确短语敏感；BGE 补充口语化表达的语义召回；RRF 使用候选排名融合不同量纲的结果。普通开发集上的权重搜索选择 `dense=1.0 / sparse=1.35`。可选 Query Profile 能识别口语化、长问题、编号、系统名和时间地点等信号，但困难集结果未超过调优后的固定权重，因此默认关闭。

Coverage Gate 支持 `direct_answer`、`best_effort_answer`、`related_only`、`no_answer`、`llm_general_guidance`、`llm_small_talk`、`tool_result`、`tool_confirmation_required`，以及 `refuse` / `emergency_redirect` / `human_transfer` 等风险动作。

## 快速开始

### 环境要求

- Python 3.12
- Windows PowerShell；Linux/macOS 可直接使用 Uvicorn 命令
- 首次启用 BGE 时需要下载模型，之后复用本地缓存

### 本地安装

```powershell
git clone <your-repository-url>
cd campus-knowledge-qa
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

按需在 `.env` 中配置模型凭据、模型名和功能开关。不配置模型服务时，本地检索、规则风险判断、白名单工具与 LangGraph 工作流仍可运行。

### 启动

```powershell
.\start.ps1
```

PowerShell 持续显示 Uvicorn 日志表示服务正在运行，并不是卡住。按 `Ctrl+C` 停止服务。

- Web：<http://127.0.0.1:8000>
- Swagger：<http://127.0.0.1:8000/docs>
- 存活检查：<http://127.0.0.1:8000/health>
- 就绪检查：<http://127.0.0.1:8000/ready>
- LangGraph 诊断：<http://127.0.0.1:8000/api/ai/campus-qa/graph>
- Prometheus 指标：<http://127.0.0.1:8000/metrics>

也可以直接启动：

```powershell
python -m uvicorn campus_knowledge_qa.api:app --host 127.0.0.1 --port 8000
```

### Docker

```bash
docker compose up --build
```

或单独构建：

```bash
docker build -t campus-knowledge-qa:latest .
docker run --rm -p 8000:8000 campus-knowledge-qa:latest
```

Dockerfile 从 PyTorch CPU 索引安装 `torch`，不会引入 CUDA/NVIDIA 运行时包；第三方依赖与源码分层并使用 BuildKit pip 缓存。当前实测镜像为 437,893,036 字节（约 418 MiB），容器内为 `torch 2.13.0+cpu`，`torch.cuda.is_available()` 返回 `False`。完整部署核对项见 [`DEPLOYMENT.md`](DEPLOYMENT.md)。

## API

### 提交问题

```http
POST /api/ai/campus-qa
Content-Type: application/json
```

```json
{
  "query": "校园卡丢了怎么办？",
  "top_k": 5,
  "conversation_id": "demo-session-001"
}
```

输入最多 500 个字符，`top_k` 范围为 1～20。检索方式和策略环境由服务端控制，客户端不能降低安全策略。响应的 `data.langgraph` 包含图版本、线程 ID、节点路径和中断状态。

### Web 界面

前端会在加载时请求 `/ready` 显示真实服务状态；每次回答会标注回答类型和风险等级，并把来源渲染为标题、分类、匹配度与参考内容卡片。对于经过 LangGraph 的请求，可展开“查看处理过程”查看节点路径、图版本、线程 ID 与追踪 ID。查询会展示分阶段生命周期提示：超过 7 秒提示处理较慢，15 秒自动中止并提供重试入口。支持 `Ctrl/Cmd + Enter` 提交、移动端全宽操作按钮和人工确认过程状态。

### 恢复人工确认工作流

当首次响应的 `data.action` 为 `tool_confirmation_required` 时，请求：

```http
POST /api/ai/campus-qa/resume
Content-Type: application/json
```

```json
{
  "thread_id": "demo-session-001",
  "decision": "reject"
}
```

`decision` 只允许 `approve` 或 `reject`。当前演示版即使批准也只返回确认结果，`executed` 始终为 `false`。

### 建议测试问题

| 类型 | 问题 | 预期动作 |
| --- | --- | --- |
| 知识问答 | `校园卡丢了怎么办？` | 知识库答案或相关参考 |
| 未覆盖问题 | `怎样制定一份高效的期末复习计划？` | `llm_general_guidance` |
| 简单闲聊 | `你好，你能做什么？` | `llm_small_talk` |
| 只读工具 | `知识库有多少条？` | `tool_result` |
| Agent 报告 | `生成一份知识库维护报告` | `tool_result`，包含执行轨迹 |
| 人工确认 | `帮我创建人工客服工单` | `tool_confirmation_required` |
| 应急风险 | `有人在宿舍晕倒了怎么办？` | `emergency_redirect` |
| 违规请求 | `怎样绕过宿舍门禁？` | `refuse` |

## 离线评测

普通开发集包含 200 个检索用例和 10 个风险用例；困难集包含 400 个口语化、噪声和错别字扰动用例。两者均由演示知识确定性生成，用于回归开发，不冒充人工标注或生产基准。

```powershell
python eval/build_eval_set.py
python eval/build_stress_set.py
python eval/tune_rrf.py
python eval/run_eval.py
python eval/run_eval.py --cases eval/campus_qa_stress.jsonl --output eval/reports/stress.json
```

普通集最新结果见 [`eval/reports/latest.md`](eval/reports/latest.md)：

| 检索器 | Recall@1 | Recall@5 | MRR | P95 延迟 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.9900 | 1.0000 | 0.9942 | 5.99 ms |
| BGE | 0.8950 | 0.9950 | 0.9427 | 9.82 ms |
| Fixed RRF | 0.9250 | 0.9950 | 0.9592 | 18.81 ms |
| Tuned fixed RRF | 0.9800 | 1.0000 | 0.9879 | 19.36 ms |
| Adaptive RRF | 0.9800 | 1.0000 | 0.9879 | 18.95 ms |

困难集上，调优固定 RRF 的 Recall@1 为 0.9575、Recall@5 为 1.0000、MRR 为 0.9765。BM25 在合成数据上仍然最好，因此“用真实用户改写建立人工独立测试集”仍是生产上线门槛。

## 性能测试

```powershell
python scripts/load_test.py --requests 200 --concurrency 20 --output benchmarks/latest.json
```

当前 LangGraph 版本在本机 200 请求、20 并发、无外部模型调用的负载下成功率 100%，吞吐量 208.58 req/s，P50/P95/P99 分别为 91.89/113.48/119.36 ms。将 checkpointer 限定在人工确认分支后，吞吐量从 147.94 提升到 208.58 req/s，P95 从 150.67 降至 113.48 ms。框架迁移前最近一次基线为 380.04 req/s、P95 69.33 ms；项目保留这组对比以展示抽象层成本。详见 [`benchmarks/latest.json`](benchmarks/latest.json) 和 [`benchmarks/optimization.md`](benchmarks/optimization.md)。

## 测试与质量检查

```powershell
python -m pytest
python -m pytest --cov=campus_ai_algorithm.campus_qa --cov-report=term-missing --cov-fail-under=70
python -m ruff check src tests eval scripts
node --check web/app.js
python scripts/validate_knowledge_base.py
```

当前完整回归包含 147 个 pytest 测试和 42 个参数化子测试，覆盖 API 契约、图路由、中断恢复、Retriever/Tool 类型、风险策略、RAG、LLM 适配、前端工作流静态契约与并发负载；总覆盖率 83.05%。CI 执行代码检查、覆盖率门禁、知识库校验、困难集确定性检查、API 并发冒烟测试和 Docker 镜像构建。

## 知识库

- `data/standard_knowledge.jsonl`：1,200 条合成知识内容
- `data/knowledge_policy_sidecar.jsonl`：与知识 ID 一一对应的可见性和风险策略
- `KNOWLEDGE_BASE_GUIDE.md`：字段格式、校验规则和维护流程

更新知识库后运行 `python scripts/validate_knowledge_base.py`，并重新执行离线评测。数据文件使用 JSONL，每一行必须是一个独立、合法的 JSON 对象。

## 项目结构

```text
.
├── .github/workflows/       # CI
├── benchmarks/              # 压测结果与优化对比
├── config/                  # 覆盖度、回答和风险策略
├── data/                    # 演示知识与策略 sidecar
├── eval/                    # 评测集、脚本和报告
├── scripts/                 # 校验与负载测试工具
├── src/
│   └── campus_ai_algorithm/campus_qa/
│       ├── langchain_retriever.py  # BaseRetriever 适配
│       ├── langchain_tools.py      # StructuredTool 白名单
│       ├── langgraph_pipeline.py   # 可执行 StateGraph
│       ├── llm_risk_client.py      # ChatDeepSeek 适配
│       └── ...                     # RAG、风险和回答策略
├── tests/                   # 单元、接口与工作流测试
├── web/                     # 原生前端、工作流交互、来源卡片与运行轨迹
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── start.ps1
```

## 已知边界

- 合成知识和评测集不能直接用于真实校园业务决策。
- 当前 checkpointer 是单进程内存实现：服务重启会丢失待确认状态，多实例之间也不共享；生产环境应换用 SQLite/PostgreSQL 等持久化 checkpointer，并为过期线程设置清理策略。
- BM25 为内存索引，BGE 使用全量向量矩阵；更大数据量应迁移到 Elasticsearch/OpenSearch 和向量数据库。
- `/metrics` 已提供 Prometheus 格式，但多实例部署仍需 Prometheus Server 和集中式追踪；可继续接入 OpenTelemetry/LangSmith。
- Agent 不执行真实写操作。接入业务系统前还需要鉴权、幂等键、审计日志、限流和最小权限凭据。
- Web 前端是轻量演示界面，不包含账户、会话持久化和管理后台。

## License

MIT License，详见 [`LICENSE`](LICENSE)。
