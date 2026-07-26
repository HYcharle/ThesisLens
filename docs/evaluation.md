# FinScope 评估指标说明

本文档定义 FinScope 评估框架（`backend/app/evaluation/`）中每个指标的含义、计算方法、数据格式和人工标注说明。

所有指标实现位于 `backend/app/evaluation/metrics.py`，运行器位于 `backend/app/evaluation/runner.py`。

---

## 1. 指标设计原则

- **边界安全**：空列表返回 0.0（或合适的零值字典）；除零返回 0.0
- **诚实性**：`report_adoption_rate` 在无人工数据时返回 `None`（N/A），**绝不伪造或估算**
- **模糊匹配**：文本比较使用 `SequenceMatcher` 模糊匹配而非精确相等，以适应表述差异
- **确定性**：使用 FakeModelProvider 运行时结果可复现

---

## 2. 检索类指标

### 2.1 document_recall@k（文档召回率）

**定义**：gold 文档中有多少比例出现在系统检索的 top-k 结果中。

**计算**：
```
document_recall@k = |top_k(retrieved) ∩ gold| / |gold|
```

**参数**：
- `retrieved`: 系统检索的文档 ID 列表（按排名排序）
- `gold`: 应检索到的 gold 文档 ID 列表
- `k`: 截断排名（默认 5）

**边界**：gold 为空时返回 0.0。

---

### 2.2 evidence_recall@k（证据召回率）

**定义**：gold 证据段落中有多少比例被系统检索到（模糊匹配）。

**匹配规则**：每条 gold 证据最多匹配一次，需同时满足：
1. 相同 `document_id`
2. 相同 `page`
3. 文本重叠度 ≥ 0.6（SequenceMatcher ratio）

**计算**：
```
evidence_recall@k = 匹配到的 gold 证据数 / |gold|
```

**参数**：
- `retrieved`: 检索到的证据列表 `[{document_id, page, text}]`
- `gold`: gold 证据列表 `[{document_id, page, text}]`
- `k`: 截断排名（默认 10）

---

## 3. 引用类指标

### 3.1 citation_precision（引用精确率）

**定义**：标记为 SUPPORTED 的引用占总引用的比例。

**计算**：
```
citation_precision = SUPPORTED 数量 / 总引用数
```

**参数**：
- `citations`: 引用列表，每条含 `status` 字段（SUPPORTED / UNSUPPORTED / PARTIAL）

---

### 3.2 citation_completeness（引用完整性）

**定义**：需要引用的 claim 中有多少比例至少有一个有效引用。

**规则**：
- claim 默认 `needs_citation=True`
- "有效引用"指 status 为 SUPPORTED 或 PARTIAL 的引用

**计算**：
```
citation_completeness = 有有效引用的 claim 数 / 需要引用的 claim 数
```

**参数**：
- `claims`: `[{id, text, needs_citation?}]`
- `citations`: `[{claim_id, status}]`

---

### 3.3 page_accuracy（页码准确率）

**定义**：引用指向的页码是否正确，分严格和宽松两种。

**计算**：
- `strict`：页码精确匹配
- `lenient_plus_1`：允许 ±1 页容差

```
strict = 精确匹配数 / 总引用数
lenient_plus_1 = (精确匹配 + ±1 匹配)数 / 总引用数
```

**参数**：
- `citations`: `[{document_id, page_index}]`
- `gold_pages`: `[{document_id, page_index}]`

**返回**：`{"strict": float, "lenient_plus_1": float}`

---

## 4. 计算类指标

### 4.1 calculation_accuracy（计算准确率）

**定义**：从多个维度评估系统计算结果的正确性。

**匹配规则**：系统计算与 gold 通过 `id` 精确匹配或 `description` 模糊匹配（重叠 ≥ 0.5）配对。

**评估维度**：

| 子指标 | 含义 | 判定标准 |
|--------|------|---------|
| `input_accuracy` | 输入值正确率 | 各输入数值容差 1% |
| `formula_accuracy` | 公式正确率 | 公式文本模糊匹配 ≥ 0.7 |
| `unit_accuracy` | 单位正确率 | 单位字符串精确相等（忽略大小写） |
| `result_accuracy` | 结果正确率 | 数值容差 1% |
| `overall` | 完全正确率 | 四个维度全部通过 |

**数值容差**（`_numeric_close`）：
```
|a - b| / max(|a|, 1e-9) <= 0.01
```

**参数**：
- `calculations`: `[{id?, description, inputs, formula, unit, result}]`
- `gold`: 同结构

**返回**：含 5 个子指标的字典。

---

## 5. 风险检测指标

### 5.1 risk_precision_recall_f1（风险检测 P/R/F1）

**定义**：风险点检测的精确率、召回率和 F1。

**匹配规则**：检测到的风险与 gold 通过 `description` 模糊匹配 + `type` 匹配加权（type 相同 +0.2），总分 ≥ 0.5 视为匹配。每条 gold 最多匹配一次。

**计算**：
```
precision = TP / (TP + FP) = TP / |detected|
recall    = TP / (TP + FN) = TP / |gold|
f1        = 2 * precision * recall / (precision + recall)
```

**额外指标**：

| 子指标 | 含义 |
|--------|------|
| `high_risk_recall` | 高/危急（high/critical）严重等级的召回率 |
| `weighted_recall` | 按严重度加权的召回率（critical=3, high=2, medium=1, low=0.5） |

**参数**：
- `detected`: `[{type, description, severity?}]`
- `gold`: 同结构

**返回**：`{precision, recall, f1, high_risk_recall, weighted_recall}`

---

## 6. 任务级指标

### 6.1 task_success_rate（任务成功率）

**定义**：成功完成的运行占总运行的比例。

**判定**：`status == "completed"` 且 `error` 为空。

**计算**：
```
task_success_rate = 成功运行数 / 总运行数
```

---

## 7. 工具调用指标

### 7.1 tool_call_stats（工具调用统计）

**定义**：工具调用的耗时分布和异常率。

**返回字段**：

| 字段 | 含义 |
|------|------|
| `mean` | 平均耗时（ms） |
| `p50` | 中位数耗时 |
| `p95` | 95 分位耗时 |
| `success_mean` | 成功调用平均耗时 |
| `failure_mean` | 失败调用平均耗时 |
| `duplicate_rate` | 重复调用比例（status=duplicate） |
| `invalid_rate` | 无效调用比例（status=invalid） |

**参数**：`tool_calls`: `[{duration_ms, status}]`，status ∈ {success, failure, duplicate, invalid}

---

## 8. 成本指标

### 8.1 token_cost_stats（Token 与成本统计）

**定义**：跨运行的 token 用量和成本分布。

**返回字段**：

| 字段 | 含义 |
|------|------|
| `avg_input` | 平均输入 token |
| `avg_output` | 平均输出 token |
| `avg_total` | 平均总 token |
| `p95_total` | 95 分位总 token |
| `avg_cost` | 平均成本 |
| `p95_cost` | 95 分位成本 |

**参数**：`runs`: `[{input_tokens, output_tokens, cost}]`

---

## 9. 延迟指标

### 9.1 latency_stats（延迟统计）

**定义**：跨运行的首 token 延迟和端到端延迟分布。

**返回字段**：

| 字段 | 含义 |
|------|------|
| `ttft_p50` | 首 token 延迟中位数（ms） |
| `ttft_p95` | 首 token 延迟 95 分位 |
| `e2e_p50` | 端到端延迟中位数 |
| `e2e_p95` | 端到端延迟 95 分位 |

**参数**：`runs`: `[{ttft_ms, e2e_ms}]`
- `ttft_ms` = time to first token（首 token 时间）
- `e2e_ms` = end-to-end（端到端总耗时）

---

## 10. 人工采纳指标

### 10.1 report_adoption_rate（报告采纳率）

**定义**：从人工评审数据统计报告的采纳情况。

**重要**：当没有人工评审数据时返回 `None`（N/A）。**此指标绝不伪造或估算。**

**返回字段**（有人工数据时）：

| 字段 | 含义 |
|------|------|
| `adoption_rate` | 完全采纳（无修改）比例 |
| `edit_rate` | 采纳但有修改比例 |
| `rejection_rate` | 拒绝比例 |
| `total_reviews` | 评审总数 |

**参数**：`reviews`: `[{adopted: bool, edited: bool, rejected: bool}]`

> 自动化 benchmark 中无人工数据，此指标恒为 `None`。要获得真实采纳率，需在实际使用中收集人工评审反馈。

---

## 11. 百分位计算

`percentile(values, p)` 使用线性插值（与 numpy 默认 'linear' 方法一致）：

```
rank = (p / 100) * (n - 1)
lower = floor(rank), upper = ceil(rank)
frac = rank - lower
result = values[lower] * (1 - frac) + values[upper] * frac
```

空列表返回 0.0。

---

## 12. 数据格式说明

### 12.1 Benchmark 任务格式（tasks.jsonl）

每行一个 JSON 对象：

```json
{
  "task_id": "task_001",
  "task_type": "financial_research",
  "query": "华信科技2024年的营业收入是多少？",
  "gold_documents": ["sample_annual_report.txt"],
  "gold_evidence": [
    {"document_id": "sample_annual_report.txt", "page": 1, "text": "营业收入人民币32.56亿元"}
  ],
  "gold_claims": [
    {"id": "claim_001_1", "text": "营业收入为32.56亿元", "needs_citation": true}
  ],
  "gold_calculations": [
    {"id": "calc_001", "description": "营收增长率", "inputs": {"a": 32.56, "b": 27.43},
     "formula": "(a-b)/b*100", "unit": "%", "result": 18.70}
  ],
  "gold_risks": [
    {"type": "accounts_receivable", "description": "应收账款增长较快", "severity": "high"}
  ],
  "gold_pages": [
    {"document_id": "sample_annual_report.txt", "page_index": 1}
  ]
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `task_id` | string | 任务唯一标识 |
| `task_type` | string | `financial_research` 或 `risk_review` |
| `query` | string | 用户查询 |
| `gold_documents` | list[str] | 应检索的文档 ID |
| `gold_evidence` | list[dict] | 支持答案的证据段落 |
| `gold_claims` | list[dict] | 答案应包含的 claim |
| `gold_calculations` | list[dict] | 应执行的计算 |
| `gold_risks` | list[dict] | 应识别的风险 |
| `gold_pages` | list[dict] | 正确的引用页码 |

### 12.2 评估报告格式（benchmark-report.json）

```json
{
  "eval_id": "abc123",
  "timestamp": "2026-07-24T01:00:00Z",
  "model": "fake-model",
  "benchmark_file": "benchmark/tasks.jsonl",
  "task_count": 8,
  "task_results": [
    {"task_id": "task_001", "status": "completed", "scores": {...},
     "input_tokens": 100, "output_tokens": 50, "cost": 0.001,
     "ttft_ms": 10, "e2e_ms": 100, "tool_call_count": 1}
  ],
  "aggregate_metrics": {
    "task_success_rate": 1.0,
    "tool_call_stats": {...},
    "token_cost_stats": {...},
    "latency_stats": {...},
    "report_adoption_rate": null,
    "avg_scores": {...}
  }
}
```

---

## 13. 人工标注说明

gold 数据需要人工标注。完整指南见 `benchmark/README.md`，要点如下：

### 标注流程

1. **选择文档**：从数据集中选择一份金融文档（年报、招股书等）
2. **编写查询**：写一个需要查事实/做计算/识别风险/跨章节引用的自然语言问题
3. **标注 gold_documents**：列出回答所需的文档 ID（通常 1-3 个）
4. **标注 gold_evidence**：逐字复制支持答案的段落，记录 document_id + page（0 起始）+ text
5. **标注 gold_claims**：列出正确答案应包含的事实陈述，标记 needs_citation
6. **标注 gold_calculations**（如适用）：记录输入值、公式、单位、正确结果
7. **标注 gold_risks**（risk_review 任务）：记录风险类型、描述、严重度
8. **标注 gold_pages**：记录引用应指向的正确页码

### 质量要求

1. **准确性**：所有 gold 数据必须可验证正确，数字需对照原文核对
2. **完整性**：包含所有相关证据，而非仅第一个找到的段落
3. **一致性**：同一文档在不同任务中使用一致的文档 ID 和页码编号
4. **难度混合**：兼顾简单（单事实查找）和困难（多步推理）任务
5. **无歧义**：若查询可能有多个有效答案，在 `notes` 字段说明

### 标注模板

`benchmark/annotation_template.jsonl` 提供空白模板，含 `annotator`、`annotation_date`、`notes` 元数据字段。

---

## 14. 运行 Benchmark

```bash
cd backend
python -m app.evaluation.runner \
    --benchmark ../benchmark/tasks.jsonl \
    --output ../benchmark-report.json
```

**关于分数的诚实说明**：

默认 benchmark 使用 `FakeModelProvider` 运行，它返回预设的固定响应，**不会真正理解文档内容**。因此：

- 检索/引用/计算类指标分数会偏低，**这是预期且诚实的行为**
- `task_success_rate` 会较高（因为 fake 流程不会报错）
- `report_adoption_rate` 恒为 `None`（无人工数据）

要获得反映真实模型能力的分数，需修改 `runner.py` 中的 `_create_fake_provider`，改用真实模型网关（QwenProvider / OpenAIProvider）并接入真实的检索和工具执行。当前自动化 benchmark 主要用于验证评估管线本身的正确性和确定性，而非衡量模型质量。
