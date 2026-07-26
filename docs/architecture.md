# FinScope 系统架构

本文档描述 FinScope 的系统架构、Agent 状态机、工具调用流程、SSE 事件流和数据模型关系。

---

## 1. 系统架构图

FinScope 采用模块化单体架构。所有后端功能在一个 FastAPI 进程内按模块划分，避免微服务带来的运维复杂度，同时保持模块边界清晰。

```
┌──────────────────────────────────────────────────────────────────────┐
│                          客户端层                                      │
│  ┌────────────────────────────────────────────────────────────────┐  │
│  │  React SPA (Vite + TailwindCSS)                                 │  │
│  │  - LoginPage / WorkspacePage / DocumentsPage                    │  │
│  │  - ResearchPage / RiskReviewPage / ReportPage / RunMetricsPage  │  │
│  │  - useSSE Hook (EventSource 实时事件订阅)                        │  │
│  │  - PdfPanel (react-pdf 原文展示)                                 │  │
│  └────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────┬───────────────────────────────────────┘
                               │ HTTP REST + SSE
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│                       API 层 (FastAPI Router)                          │
│  auth │ workspaces │ documents │ runs │ findings │ reports │ sse      │
│  └─ JWT 鉴权 (deps.get_current_user)                                  │
│  └─ 工作区角色校验 (require_workspace_role)                            │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
┌───────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  文档处理管线   │    │   Agent 编排层    │    │   业务服务层      │
│  documents/   │    │   agent/        │    │   services/     │
│  ─────────    │    │   ─────────     │    │   ─────────     │
│  parser       │    │  StateGraph     │    │  run_service    │
│  chunker      │    │  AgentHarness   │    │  (运行生命周期   │
│  table_extract│    │  nodes (9个)    │    │   + SSE 总线)   │
│  metadata     │    │  state          │    │                 │
│  pipeline     │    │                 │    │                 │
└───────┬───────┘    └────────┬────────┘    └────────┬────────┘
        │                     │                      │
        │            ┌────────┴────────┐             │
        │            ▼                 ▼             │
        │   ┌───────────────┐  ┌───────────────┐    │
        │   │  模型网关       │  │  工具系统       │    │
        │   │  gateway/     │  │  tools/       │    │
        │   │  ─────────    │  │  ─────────    │    │
        │   │  qwen         │  │  14 个工具     │    │
        │   │  openai       │  │  registry     │    │
        │   │  fake         │  │  (校验/超时/   │    │
        │   │  pricing      │  │   去重/截断)   │    │
        │   └───────────────┘  └───────┬───────┘    │
        │                              │            │
        ▼                              ▼            ▼
┌──────────────────────────────────────────────────────────────┐
│                       检索引擎 retrieval/                       │
│  query_parser → fts (BM25) → hybrid (融合+领域规则) →           │
│  compress (证据压缩) → numerical (数值提取)                     │
└──────────────────────────────┬───────────────────────────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
┌───────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  PostgreSQL   │    │     Redis       │    │   文件存储        │
│  (ORM 持久化)  │    │  (SSE/未来队列)  │    │  (上传文档)      │
└───────────────┘    └─────────────────┘    └─────────────────┘
```

---

## 2. Agent 状态图

Agent 核心是一个纯 Python 异步状态机（`app/agent/graph.py`），不依赖 LangGraph。状态机由节点（handler）和带条件的边（Edge）组成，运行直到到达终态（COMPLETE / FAILED）或耗尽预算。

```
                          ┌─────────────┐
                          │   START     │
                          └──────┬──────┘
                                 ▼
                       ┌──────────────────┐
                       │    CLASSIFY      │  判定 task_type
                       │  (任务分类)       │  (research / risk_review)
                       └────────┬─────────┘
                                ▼
                       ┌──────────────────┐
                       │      PLAN        │  生成 3-7 个子问题
                       │  (研究规划)       │
                       └────────┬─────────┘
                                ▼
                       ┌──────────────────┐
                       │ SELECT_DOCUMENTS │  检索相关文档
                       │  (文档选择)       │
                       └────────┬─────────┘
                                ▼
              ┌────────►┌──────────────────┐
              │         │  RESEARCH_LOOP   │  逐子问题调用工具
              │         │  (证据收集循环)    │  收集证据
              │         └────────┬─────────┘
              │                  ▼
              │         ┌──────────────────┐
              │         │  EVIDENCE_GATE   │  检查证据覆盖率
              │         │  (证据门控)       │
              │         └────────┬─────────┘
              │                  │
              │      覆盖率<60%   │  覆盖率>=60%
              │      且重试<3次   │  或重试>=3次
              └──────────────────┤
                                 ▼
                       ┌──────────────────┐
                       │     ANALYZE      │  调用计算器/对比工具
                       │   (分析归纳)      │  生成 findings
                       └────────┬─────────┘
                                ▼
                       ┌──────────────────┐
                       │     VERIFY       │  验证引用 + 验证计算
                       │   (验证核查)      │
                       └────────┬─────────┘
                                │
            ┌───────────────────┼───────────────────┐
            │                   │                   │
       计算失败             引用失败              全部通过
            │                   │                   │
            ▼                   ▼                   ▼
       回到 ANALYZE       回到 RESEARCH_LOOP   ┌──────────┐
                                                │  DRAFT   │ 生成带引用答案
                                                │ (起草)    │ (流式输出)
                                                └────┬─────┘
                                                     │
                              ┌──────────────────────┴──────────┐
                              │                                  │
                       task=research                       task=risk_review
                              │                                  │
                              ▼                                  ▼
                       ┌─────────────┐                  ┌──────────────────┐
                       │  COMPLETE   │                  │  HUMAN_REVIEW    │
                       │   (完成)     │                  │  (人工复核门控)    │
                       └─────────────┘                  └────────┬─────────┘
                                                                │
                                                    needs_approval?
                                                    ┌───────────┴──────────┐
                                                    │ 是                    │ 否
                                                    ▼                      ▼
                                            ┌──────────────┐        ┌─────────────┐
                                            │   PAUSED     │        │  COMPLETE   │
                                            │ (暂停等审批)  │        │   (完成)     │
                                            └──────┬───────┘        └─────────────┘
                                                   │ approve()
                                                   ▼
                                            ┌─────────────┐
                                            │  COMPLETE   │
                                            └─────────────┘

  任意状态 ──[token 预算超限 / 步数超限]──► DRAFT (强制收尾)
  任意状态 ──[节点异常 / 取消]──────────► FAILED
```

**关键分支规则**（`build_default_graph`）：

| 当前状态 | 条件 | 跳转 |
|---------|------|------|
| EVIDENCE_GATE | 覆盖率 < 0.6 且重试 < 3 | RESEARCH_LOOP |
| VERIFY | 存在未通过的计算 | ANALYZE |
| VERIFY | 存在未通过的引用 | RESEARCH_LOOP |
| DRAFT | task_type == risk_review | HUMAN_REVIEW |
| HUMAN_REVIEW | needs_approval | PAUSED (FAILED 占位) |
| 任意 | token 超限 / 步数超限 | DRAFT |

---

## 3. Tool 调用流程

工具系统（`app/tools/registry.py`）提供统一的校验、超时、去重、截断能力。AgentHarness（`app/agent/harness.py`）在此基础上增加空结果恢复和事件发射。

```
Agent 节点 (research/analyze/verify)
        │
        │ call_tool(state, tool_name, arguments)
        ▼
┌─────────────────────────────────────────────────┐
│  AgentHarness.call_tool                          │
│                                                  │
│  1. 去重检测                                      │
│     最近 3 次调用中是否有相同 tool+args？           │
│     └─ 是 → 返回缓存结果 (status=skipped)         │
│                                                  │
│  2. 参数校验                                      │
│     _validate_tool_args (Pydantic schema)        │
│                                                  │
│  3. 发射 tool.started 事件                        │
│                                                  │
│  4. 带超时执行                                    │
│     asyncio.wait_for(registry.execute, timeout)  │
│     └─ 超时 → status=error, error_type=TIMEOUT   │
│     └─ 异常 → status=error, error_type=TOOL_ERROR│
│                                                  │
│  5. 空结果恢复                                    │
│     _is_empty_result? → _recover_empty           │
│     (放宽 query / 增大 top_k / 移除 filters，     │
│      最多重试 2 次)                               │
│                                                  │
│  6. 记录 tool_call + 发射 tool.completed          │
│                                                  │
│  7. 持久化到 DB (tool_calls 表)                   │
└─────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────┐
│  ToolRegistry.execute                            │
│  ─ Pydantic 参数校验 (ValidationError)           │
│  ─ asyncio.wait_for (工具级超时)                  │
│  ─ truncate_result (结果截断到 4000 字符)         │
│  ─ 返回 ToolResult                               │
└─────────────────────────────────────────────────┘
        │
        ▼
   具体工具 (14 个)
   ─ 检索类: search_documents, search_evidence, read_section,
            read_page, search_tables
   ─ 分析类: financial_calculator, compare_metrics,
            compare_documents, regulation_search
   ─ 验证类: detect_conflicts, evidence_coverage,
            verify_citations, verify_calculations
   ─ 输出类: create_report
```

每个工具继承 `BaseTool`，实现：
- `name` / `description` / `parameters` (Pydantic Model)
- `execute(params, workspace_id, **kwargs)` 异步方法
- `to_openai_schema()` 自动转换为 OpenAI function calling 格式

---

## 4. SSE 事件流程

SSE（Server-Sent Events）用于向前端实时推送 Agent 运行过程（`app/api/sse.py` + `app/services/run_service.py`）。

```
┌──────────┐  POST /api/runs   ┌──────────────┐
│  前端     │ ────────────────► │  run_service │
│ (useSSE) │  返回 run_id (202) │  创建并启动   │
└────┬─────┘                   └──────┬───────┘
     │                                │ 后台 asyncio.Task
     │  GET /api/runs/{id}/events     │ 运行 AgentHarness
     │  (EventSource, 可带            ▼
     │   Last-Event-ID 头)     ┌──────────────────┐
     └────────────────────────► │  AgentHarness    │
                                │  通过 callback   │
                                │  发射事件         │
                                └────────┬─────────┘
                                         │ _emit(event, data)
                                         ▼
                                ┌──────────────────┐
                                │  run_service     │
                                │  1. 持久化到 DB   │
                                │     (run_events, │
                                │      带 event_seq)│
                                │  2. _publish 到   │
                                │     内存订阅队列   │
                                └────────┬─────────┘
                                         │
                          ┌──────────────┴──────────────┐
                          ▼                              ▼
                  ┌──────────────┐              ┌──────────────┐
                  │ 实时订阅者     │              │  断线重连      │
                  │ (asyncio     │              │  先从 DB 回放  │
                  │  Queue)      │              │  seq > last_id │
                  └──────┬───────┘              │  再切实时流     │
                         │                      └──────────────┘
                         ▼
              ┌────────────────────┐
              │  sse_event_generator│
              │  ─ 格式化为 SSE      │
              │    event:/data:/id: │
              │  ─ 每 15s 心跳       │
              │    (: heartbeat)    │
              │  ─ 终态时关闭流       │
              └─────────┬──────────┘
                        │ text/event-stream
                        ▼
                   ┌──────────┐
                   │   前端    │ 解析事件，更新 UI
                   │ ToolTime- │ (工具时间线/流式答案)
                   │ line 等   │
                   └──────────┘
```

**事件类型：**

| 事件 | 触发时机 | data 内容 |
|------|---------|----------|
| `run.started` | 运行开始 | run_id, workspace_id, task_type |
| `step.started` / `step.completed` | 每个状态节点进出 | step, step_count |
| `plan.created` | PLAN 节点完成 | plan (子问题列表) |
| `tool.started` / `tool.completed` / `tool.failed` | 工具调用 | tool, arguments, elapsed_ms |
| `answer.delta` | DRAFT 流式输出 | delta (增量文本) |
| `run.completed` | 运行成功 | answer, cost, tokens, step_count |
| `run.failed` | 运行失败/取消 | status, error |

**重连机制：** 前端 EventSource 断开后重连时携带 `Last-Event-ID`，服务端先从 `run_events` 表回放 `event_seq > last_id` 的持久化事件，再切换到实时队列，保证事件不丢失。

---

## 5. 数据模型关系

ORM 模型定义在 `app/models/`，分为五大类。

```
┌─────────────────────────────────────────────────────────────────┐
│  用户与工作区 (user.py)                                            │
│                                                                   │
│  User ──┬──< WorkspaceMember >──┬── Workspace                     │
│         │      (role: owner/    │       │                         │
│         │       editor/viewer)  │       ├──< Document             │
│         └───────────────────────┘       │                         │
└─────────────────────────────────────────┼─────────────────────────┘
                                          │
┌─────────────────────────────────────────▼─────────────────────────┐
│  文档结构 (document.py)                                             │
│                                                                    │
│  Document ──┬──< DocumentPage      (按物理页)                       │
│             ├──< DocumentSection   (章节层级, parent_id 自引用)     │
│             ├──< DocumentChunk     (检索单元, chunk_type)           │
│             └──< DocumentTable ──< DocumentTableCell               │
│  status: uploaded→parsing→chunking→indexing→ready / failed        │
└────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────┐
│  Agent 运行 (agent.py)                                               │
│                                                                     │
│  Conversation ──< Message                                          │
│                                                                     │
│  AgentRun ──┬──< RunStep      (每个状态节点记录)                     │
│             ├──< RunEvent     (SSE 事件持久化, event_seq)            │
│             ├──< ToolCall     (工具调用记录)                         │
│             └──< Checkpoint   (暂停时状态快照)                       │
│  status: pending→running→paused→completed / failed / cancelled     │
└────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────┐
│  证据与引用 (evidence.py)                                            │
│                                                                     │
│  AgentRun ──< Evidence ──< Citation >── Claim                     │
│                 │                       (claim 关联多个 citation)    │
│                 └── 指向 Document / DocumentChunk                   │
│  AgentRun ──< Calculation  (数值计算记录, is_verified)              │
└────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────┐
│  风险与报告 (risk.py)                                                │
│                                                                     │
│  RiskTemplate ──< RiskTemplateItem  (风险检查项模板)                 │
│                                                                     │
│  AgentRun ──< Finding ──< FindingReview  (人工复核动作)              │
│               (level: high/medium/low/info)                         │
│               (status: detected→needs_review→confirmed/rejected)    │
│                                                                     │
│  Workspace ──< Report ──< ReportVersion  (Markdown 版本)            │
│                └──< ReviewComment                                   │
│                                                                     │
│  评估: EvaluationTask / EvaluationRun / EvaluationMetric            │
│  审计: ModelUsage (token/成本) / AuditLog (操作日志)                 │
└────────────────────────────────────────────────────────────────────┘
```

**核心关系链：**

```
Workspace ──< Document ──< DocumentChunk
                │                ▲
                ▼                │ (引用来源)
            AgentRun ──< Evidence ──< Citation ──> Claim
                │
                ├──< Finding (风险点) ──< FindingReview
                ├──< Calculation (计算)
                └──< Report (报告)
```

---

## 6. 文档处理管线

文档上传后触发异步处理管线（`app/documents/pipeline.py`），状态机驱动：

```
UPLOADED → PARSING → CHUNKING → INDEXING → READY
              │          │          │
              └──────────┴──────────┴──→ FAILED (任一阶段出错)

  PARSING   : parse_document (PyMuPDF/docx/openpyxl) → 页面文本
  CHUNKING  : build_structural_chunks → 章节 + 结构化 chunk
  表格提取   : extract_tables_from_chunks → 表格 + 单元格
  元数据     : extract_metadata → 实体名/年份/类别/货币/单位
  INDEXING  : 写入元数据，标记 READY
```

---

## 7. 检索引擎

两阶段混合检索（`app/retrieval/hybrid.py`）：

```
查询 ──► query_parser (解析实体/年份/数字/意图/探针)
            │
            ▼
   Stage 1: DocumentCatalog.rank_documents
            (文档级粗排: 实体匹配 + 法规名 + 实体-年份绑定
             + 术语重叠 + 标题匹配 + 父子文档展开)
            │ 候选文档 (top 24)
            ▼
   Stage 2: ChunkRetriever
            ├─ BM25 多探针检索 (fts_index)
            └─ 可选向量检索 (Embedding API 配置后启用)
            │ 加权融合
            ▼
   领域规则加权 (_apply_domain_rules)
            ├─ 法规名精确匹配
            ├─ 实体-年份绑定
            ├─ 财报年份配对
            ├─ 封面/关键数值检测
            └─ 领域 profile (insurance/regulation/bond)
            │
            ▼
   章节展开 (_expand_sections, 兄弟/父级上下文)
            │
            ▼
   去重 + 预算控制 (_dedup_and_budget)
            │
            ▼
        检索结果
```

**优雅降级：** 若未配置 Embedding API，系统仅用 BM25 + 领域规则，仍可正常工作。
