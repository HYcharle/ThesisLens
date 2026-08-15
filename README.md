# ThesisLens

ThesisLens 是“权益投资逻辑动态追踪与反证工作台”。本次本地 Demo 已将原项目改造成工作簿闭环：所有研究事实、计算、证据和结论只来自指定 XLSX，不访问其中的 URL，也不读取其他 PDF、Word、数据库或项目文件。

## 本地 ThesisLens Demo

Excel 在 ThesisLens 中只作为业务流程、投资假设、指标、支持/失效条件和 Demo 材料准备参考。它不是用户上传后一次性分析的研究输入，也不会被系统直接当作事实证据。

工作簿参考文件默认放在：

```text
backend/data/thesis_lens/隆基绿能_投研材料抓取与数据整理.xlsx
```

系统后台从其中提取少量参考内容，生成候选假设、指标推荐、支持/失效条件和模拟 BC 公告文本。真正的研究材料需要在 ThesisLens 页面上传：PDF、公告、财报、研报、TXT、CSV、JSON 或图片。

```powershell
conda activate sam4
cd D:\FinScope\backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 9000
```

打开 `http://127.0.0.1:9000/`。Demo 的研究时点为 `2023-11-30`，验证区间为 `2023-12-01 至 2025-05-31`。

推荐演示顺序：

1. 建立隆基绿能公司研究档案。
2. 上传初始研报、财报、公告和结构化数据；也可以用 Excel 参考条目生成演示材料对象。
3. AI 提取候选假设，研究员点击确认、修改或删除。
4. AI 推荐关键指标，研究员筛选指标。
5. AI 生成支持条件和失效条件，研究员确认后开始跟踪。
6. 点击“模拟接收 BC 项目公告”或上传新材料，查看发生了什么、影响哪条逻辑、支持/反对证据和 AI 建议。
7. 研究员选择接受、修改、驳回或继续观察，填写理由并保存观点版本。

关键 API：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `POST` | `/api/thesis-lens/company` | 建立公司研究档案 |
| `POST` | `/api/thesis-lens/materials/upload` | 上传初始材料或新材料 |
| `POST` | `/api/thesis-lens/candidates/generate` | AI 提取投资假设候选 |
| `POST` | `/api/thesis-lens/candidates/{id}/confirm` | 研究员确认/修改/删除候选 |
| `POST` | `/api/thesis-lens/theses/{id}/indicators/recommend` | 推荐关键指标 |
| `POST` | `/api/thesis-lens/theses/{id}/conditions/confirm` | 确认支持/失效条件 |
| `POST` | `/api/thesis-lens/events/demo` | 模拟接收 BC 项目公告 |
| `POST` | `/api/thesis-lens/events/{id}/decision` | 保存研究员审核和观点版本 |
| `GET` | `/api/thesis-lens/tracking` | 持续跟踪状态 |

原 FinScope 的通用文档 Agent、上传和旧 API 仍保留，但 ThesisLens 页面使用独立研究工作区；Excel 参考读取与用户材料证据链隔离。

FinScope 是一个面向金融研究、长文档问答和风险审查的 Agent 系统。它可以读取年报、合同、法规、表格、扫描件和截图，在同一会话中完成文档解析、证据检索、数值复算、联网研究、引用核验与风险结论生成。

## 功能概览

- 多轮研究会话：保存历史消息，并将近期对话转换为独立研究问题。
- 附件暂存：粘贴图片或选择文档后先停留在输入区，点击发送后才上传。
- 多模态图片理解：原图直接发送给通义千问视觉模型，可识别截图、财务表格、图表和扫描页。
- 视觉模型降级：按照 `qwen3-vl-flash → qwen-vl-plus → qwen-vl-ocr` 顺序自动尝试。
- 长文档解析：支持 PDF、DOCX、XLSX、TXT、HTML、PNG、JPG、WEBP 和 GIF。
- 混合检索：BM25、中文分词、结构化章节、表格检索与金融领域规则。
- Agent 状态机：问题分类、计划、文档选择、研究循环、证据检查、分析、核验和撰写。
- 金融计算工具：增长率、财务比率、指标对比和计算复核。
- 风险审查：风险模板、Finding、人工批准和审查报告。
- 联网研究：配置 Tavily 后可检索公开信息，并要求回答标注来源。
- 可恢复运行：切换窗口、刷新或流连接中断后，可根据 `run_id` 恢复后台结果。
- 权限模型：JWT 登录、工作区成员及 Viewer / Editor / Owner 角色控制。
- 测试与评估：pytest 单元/接口测试、FakeProvider 和 benchmark 数据格式。

## 系统架构

```mermaid
flowchart LR
    UI[HTML / CSS / JavaScript UI] -->|HTTP + SSE| API[FastAPI API]
    API --> AUTH[JWT + Workspace RBAC]
    API --> DOC[Document Pipeline]
    API --> RUN[Agent Run Service]
    DOC --> PARSE[PyMuPDF / python-docx / openpyxl]
    DOC --> VISION[Qwen Vision Router]
    DOC --> INDEX[BM25 + jieba + Tables]
    RUN --> GRAPH[Agent State Machine]
    GRAPH --> TOOLS[Research & Finance Tools]
    GRAPH --> LLM[Qwen / OpenAI-compatible Gateway]
    TOOLS --> INDEX
    TOOLS --> WEB[Tavily]
    API --> DB[(SQLite / PostgreSQL)]
    API --> STORE[(Local File Storage)]
```

一次文档研究请求的主要流程：

```text
CLASSIFY
  → PLAN
  → SELECT_DOCUMENTS
  → RESEARCH_LOOP
  → EVIDENCE_GATE
  → ANALYZE
  → VERIFY
  → DRAFT
  → HUMAN_REVIEW（风险审查时）
```

## 技术栈

| 层级 | 技术 |
| --- | --- |
| 工作台 | HTML5、CSS、原生 JavaScript、Fetch Streaming、Session Storage |
| API | Python 3.11、FastAPI、Uvicorn、Pydantic 2 |
| 数据访问 | SQLAlchemy 2 Async、aiosqlite、asyncpg |
| Agent | 自研异步状态机、运行检查点、工具注册表、Token/步骤预算 |
| 模型网关 | DashScope 通义千问、OpenAI-compatible API、Fallback Provider |
| 图片与 OCR | Qwen VL、Pillow、PyMuPDF 页面渲染、pytesseract 可选 |
| 文档解析 | PyMuPDF、python-docx、openpyxl、BeautifulSoup |
| 检索 | rank-bm25、jieba、章节/表格/数值规则 |
| 联网检索 | Tavily API |
| 数据库 | SQLite（本地默认）、PostgreSQL 16（Docker/生产） |
| 基础设施 | Docker、Docker Compose、Nginx、Redis |
| 质量保障 | pytest、pytest-asyncio、Ruff、FakeModelProvider |

## 项目结构

```text
finscope/
├─ backend/
│  ├─ app/
│  │  ├─ agent/          # 状态机、节点、运行 Harness 与状态
│  │  ├─ api/            # 登录、工作区、文档、视觉、会话、运行、报告
│  │  ├─ documents/      # 解析、切块、元数据、表格和视觉识别
│  │  ├─ gateway/        # Qwen、OpenAI-compatible、Fake Provider
│  │  ├─ retrieval/      # BM25、查询解析、数值和工作区检索
│  │  ├─ tools/          # 搜索、阅读、计算、对比和引用验证工具
│  │  ├─ models/         # SQLAlchemy ORM
│  │  ├─ schemas/        # Pydantic API 模型
│  │  ├─ services/       # Agent 运行和业务服务
│  │  └─ main.py         # FastAPI 入口
│  ├─ tests/             # 单元、API 和回归测试
│  ├─ pyproject.toml
│  └─ Dockerfile
├─ frontend/
│  ├─ demo.html          # 工作台，由 FastAPI 根路由直接提供
│  ├─ assets/            # FinScope SVG 品牌资源
│  └─ .dockerignore
├─ scripts/
│  ├─ init_db.py         # 建表、风险模板和演示账号
│  └─ import_sample_data.py
├─ benchmark/            # 评测任务与标注模板
├─ samples/              # 可导入的示例文档
├─ docs/                 # 架构与评估说明
├─ docker-compose.yml
└─ .env.example
```

## 环境要求

- Python 3.10+，推荐 3.11
- Git
- 一个 DashScope API Key
- Tavily API Key（仅联网搜索需要）
- Docker Desktop（仅 Docker 启动需要）

## 快速开始：默认工作台

### Windows + Conda（`sam4`）

本地工作区使用已有的 Conda 环境 `sam4`：

```powershell
conda activate sam4
cd D:\FinScope\backend
python -m pip install -e ".[dev]"
Copy-Item ..\.env.example ..\.env
# 编辑 ..\.env，运行 Agent 查询前填写 MODEL_API_KEY。
python ..\scripts\init_db.py
python ..\scripts\import_sample_data.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 9000
```

打开 `http://127.0.0.1:9000`。初始化会创建演示账号
`demo@three.ai` / `demo123`；公开部署前请修改或删除该账号。

默认工作台不需要安装 Node.js 依赖。

### 1. 安装后端

```bash
git clone <your-repository-url>
cd finscope/backend

python -m venv .venv
```

Windows：

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item ..\.env.example ..\.env
```

macOS / Linux：

```bash
source .venv/bin/activate
pip install -e ".[dev]"
cp ../.env.example ../.env
```

### 2. 配置模型

编辑项目根目录的 `.env`：

```env
MODEL_PROVIDER=qwen
MODEL_NAME=qwen-plus
MODEL_API_KEY=your-dashscope-api-key
MODEL_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

VISION_MODEL=qwen3-vl-flash
VISION_FALLBACK_MODELS=qwen-vl-plus,qwen-vl-ocr
VISION_API_KEY=
VISION_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

DATABASE_URL=sqlite+aiosqlite:///./finscope.db
STORAGE_PATH=./data/uploads
JWT_SECRET_KEY=replace-with-a-long-random-string
```

`VISION_API_KEY` 为空时会复用 `MODEL_API_KEY`。

### 3. 初始化数据

在 `backend` 目录执行：

```bash
python ../scripts/init_db.py
python ../scripts/import_sample_data.py
```

初始化脚本会创建演示账号：

```text
  邮箱：demo@three.ai
密码：demo123
```

部署到公开环境前，请删除演示账号或修改密码。

### 4. 启动

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

访问：

- 工作台：http://127.0.0.1:8001
- Swagger：http://127.0.0.1:8001/docs
- 健康检查：http://127.0.0.1:8001/health
- 就绪检查：http://127.0.0.1:8001/ready

## Docker Compose

复制配置并填写至少以下字段：

```bash
cp .env.example .env
```

```env
MODEL_API_KEY=your-dashscope-api-key
JWT_SECRET_KEY=replace-with-a-long-random-string
POSTGRES_PASSWORD=replace-with-a-database-password
```

启动：

```bash
docker compose up -d --build
docker compose exec backend python scripts/init_db.py
docker compose exec backend python scripts/import_sample_data.py
```

访问：

- 工作台：http://localhost:9000
- Swagger：http://localhost:9000/docs

停止服务：

```bash
docker compose down
```

如需同时删除 Docker 数据卷：

```bash
docker compose down -v
```

## 主要环境变量

| 变量 | 用途 | 默认值/说明 |
| --- | --- | --- |
| `MODEL_PROVIDER` | 主模型提供方 | `qwen` |
| `MODEL_NAME` | 文本模型 | `qwen-plus` |
| `MODEL_API_KEY` | 文本模型密钥 | 必填 |
| `MODEL_BASE_URL` | OpenAI-compatible 地址 | DashScope compatible API |
| `MODEL_FALLBACK_*` | 文本模型备用路由 | 可选 |
| `VISION_MODEL` | 首选视觉模型 | `qwen3-vl-flash` |
| `VISION_FALLBACK_MODELS` | 视觉模型降级链 | 逗号分隔 |
| `VISION_API_KEY` | 独立视觉密钥 | 留空复用文本密钥 |
| `EMBEDDING_*` | Embedding 配置 | 可选 |
| `TAVILY_API_KEY` | 联网研究 | 可选 |
| `DATABASE_URL` | 数据库连接 | 本地建议 SQLite |
| `REDIS_URL` | Redis 地址 | Docker 默认启用 |
| `STORAGE_PATH` | 上传文件目录 | `./data/uploads` |
| `JWT_SECRET_KEY` | JWT 签名密钥 | 生产环境必须修改 |
| `AGENT_MAX_STEPS` | 单次最大 Agent 步数 | `30` |
| `AGENT_TOKEN_BUDGET` | 单次 Token 预算 | `200000` |
| `AGENT_TOOL_TIMEOUT` | 工具超时秒数 | `60` |
| `AGENT_MODEL_TIMEOUT` | 模型超时秒数 | `120` |

## 文档和图片处理

### 普通文档

1. 上传原文件并创建文档记录。
2. 按文件类型调用解析器。
3. 提取页面、章节、表格和元数据。
4. 按章节和长度生成 Chunk。
5. 写入工作区检索索引。
6. Agent 根据问题选择文档和证据。

### 图片与扫描页

1. 浏览器保留待发送附件，不会在粘贴时自动发送。
2. 点击发送后，原始图片以 Data URL 交给视觉模型。
3. 视觉模型同时返回问题答案和可索引文字。
4. 图片原文件及识别文字写入文档库。
5. 后续会话可以继续引用该图片。

图片接口支持新上传文件，也支持文档库中的既有图片：

```text
POST /api/workspaces/{workspace_id}/vision/analyze
```

## Agent 工具

工具注册表覆盖以下类别：

- 文档发现与证据搜索
- 章节、页面和表格读取
- 文档与指标对比
- 财务计算与计算复核
- 证据覆盖率检查
- 冲突检测
- 引用验证
- 法规搜索
- 报告创建

工具调用受工作区权限、步骤预算、Token 预算和超时控制。

## API 概览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/api/auth/register` | 注册 |
| `POST` | `/api/auth/login` | 登录 |
| `GET/POST` | `/api/workspaces` | 工作区列表与创建 |
| `GET/POST` | `/api/conversations` | 会话列表与创建 |
| `GET` | `/api/conversations/{id}/messages` | 历史消息 |
| `POST` | `/api/workspaces/{id}/documents` | 上传文档 |
| `GET` | `/api/documents/{id}/file` | 下载原文件 |
| `POST` | `/api/workspaces/{id}/vision/analyze` | 图片问答 |
| `POST` | `/api/runs/chat/stream` | 创建并流式执行 Agent |
| `GET` | `/api/runs/{id}` | 查询运行状态 |
| `POST` | `/api/runs/{id}/cancel` | 停止运行 |
| `POST` | `/api/runs/{id}/approve` | 批准风险结论 |
| `GET` | `/api/runs/{id}/citations` | 引用 |
| `GET` | `/api/runs/{id}/metrics` | Token、耗时与成本 |
| `GET` | `/api/workspaces/{id}/findings` | 风险发现 |
| `GET/POST` | `/api/workspaces/{id}/reports` | 报告 |

完整请求模型以 Swagger 为准。

## 测试与质量检查

```bash
cd backend

pytest -q
python -m compileall -q app
```

当前测试覆盖：

- Agent 状态机和上下文改写
- 工具注册、参数校验与超时
- 文档切块、检索、数值解析
- 登录、工作区、文档、会话和运行 API
- 图片问答及视觉上下文
- 附件可见文本与隐藏 Agent 指令分离
- 默认工作台关键行为契约

运行 benchmark：

```bash
cd backend
python -m app.evaluation.runner \
  --benchmark ../benchmark/tasks.jsonl \
  --output ../benchmark-report.json
```

## 数据与安全

仓库不会提交以下内容：

- `.env` 和真实 API Key
- SQLite/PostgreSQL 数据
- 用户上传的文档和图片
- `node_modules`、构建目录和缓存
- 本地测试报告
- 历史竞赛实现和内部迁移记录

公开部署前建议：

1. 生成高强度 `JWT_SECRET_KEY`。
2. 修改 PostgreSQL 密码和演示账号密码。
3. 限制 CORS 来源。
4. 为上传文件增加病毒扫描和生命周期策略。
5. 将 Agent 任务迁移到独立 Worker。
6. 配置 HTTPS、反向代理限流、日志脱敏和数据库备份。

## 已知限制

- 默认任务通过 API 进程内的 `asyncio` 后台任务执行；生产环境应迁移到独立队列 Worker。
- 本地检索以 BM25、规则和结构化数据为主，Embedding 配置仍属于可选增强。
- 模型可用性和免费额度由模型服务商控制，降级链不能保证始终免费。
- 图片识别质量取决于清晰度、字体大小、页面数量和模型限制。
- 金融结论需要人工核验，特别是风险审查和公开信息时效性判断。

## License

当前仓库未附加开源许可证。设为公开仓库前，请根据发布目标选择合适的许可证。
