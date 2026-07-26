# FinScope Benchmark Annotation Guide

## Overview

This directory contains benchmark data for evaluating the FinScope financial research agent. The benchmark measures retrieval quality, citation accuracy, calculation correctness, and risk detection capability.

## File Structure

```
benchmark/
  tasks.jsonl              # Synthetic benchmark tasks (8 tasks)
  annotation_template.jsonl # Template for human annotation
  README.md                # This file
```

## Task Format

Each line in `tasks.jsonl` is a JSON object with the following fields:

| Field | Type | Description |
|-------|------|-------------|
| `task_id` | string | Unique task identifier (e.g., "task_001") |
| `task_type` | string | "financial_research" or "risk_review" |
| `query` | string | The user query to evaluate |
| `gold_documents` | list[str] | Document IDs that should be retrieved |
| `gold_evidence` | list[dict] | Evidence passages that support the answer |
| `gold_claims` | list[dict] | Claims the agent should produce |
| `gold_calculations` | list[dict] | Calculations the agent should perform |
| `gold_risks` | list[dict] | Risks the agent should identify |
| `gold_pages` | list[dict] | Correct page references for citations |

## How to Annotate Gold Data

### Step 1: Select a Document

Choose a financial document (annual report, prospectus, etc.) from the competition dataset. Note the document filename.

### Step 2: Write a Query

Write a natural-language question that requires the agent to:
- Look up specific facts (revenue, profit, ratios)
- Perform calculations (growth rates, comparisons)
- Identify risks or conflicting information
- Cross-reference multiple sections

### Step 3: Annotate Gold Documents

List the document IDs that contain information needed to answer the query. Usually 1-3 documents.

```json
"gold_documents": ["annual_report_2024.pdf"]
```

### Step 4: Annotate Gold Evidence

For each piece of supporting evidence, record:
- `document_id`: which document it comes from
- `page`: the page number (0-indexed)
- `text`: the exact passage (copy verbatim from the document)

```json
"gold_evidence": [
  {"document_id": "annual_report_2024.pdf", "page": 5, "text": "营业收入为人民币32.56亿元"}
]
```

**Important**: Copy text exactly as it appears. The evaluation uses fuzzy matching (60% overlap threshold), but exact text is preferred.

### Step 5: Annotate Gold Claims

List the factual claims a correct answer should contain:
- `id`: unique claim ID (e.g., "claim_001_1")
- `text`: the claim statement
- `needs_citation`: whether this claim requires a source citation (usually true for factual claims)

### Step 6: Annotate Gold Calculations (if applicable)

For tasks requiring numerical computation:
- `id`: unique calculation ID
- `description`: what is being calculated
- `inputs`: dict of input values used
- `formula`: the formula as a string
- `unit`: the unit of the result (e.g., "%", "亿元")
- `result`: the correct numerical result

```json
"gold_calculations": [
  {
    "id": "calc_001",
    "description": "营业收入同比增长率",
    "inputs": {"revenue_2024": 32.56, "revenue_2023": 27.43},
    "formula": "(revenue_2024 - revenue_2023) / revenue_2023 * 100",
    "unit": "%",
    "result": 18.70
  }
]
```

### Step 7: Annotate Gold Risks (for risk_review tasks)

For risk identification tasks:
- `type`: risk category (market_competition, technology, customer_concentration, accounts_receivable, exchange_rate, regulatory, etc.)
- `description`: description of the risk
- `severity`: one of "critical", "high", "medium", "low"

### Step 8: Annotate Gold Pages

Record the correct page numbers where citations should point:
- `document_id`: the document
- `page_index`: 0-indexed page number

### Step 9: Record Metadata

- `annotator`: your name or ID
- `annotation_date`: ISO date (YYYY-MM-DD)
- `notes`: any additional context or ambiguity notes

## Quality Guidelines

1. **Accuracy**: All gold data must be verifiably correct. Double-check numbers against the source document.
2. **Completeness**: Include ALL relevant evidence, not just the first passage found.
3. **Consistency**: Use consistent document IDs and page numbering across tasks for the same document.
4. **Difficulty mix**: Aim for a mix of easy (single fact lookup) and hard (multi-step reasoning) tasks.
5. **No ambiguity**: If a query could have multiple valid answers, note this in the `notes` field.

## Running the Benchmark

```bash
cd backend
python -m app.evaluation.runner --benchmark ../benchmark/tasks.jsonl --output ../benchmark-report.json
```

## Metrics Computed

| Metric | Description |
|--------|-------------|
| document_recall@5 | Fraction of gold documents in top-5 retrieved |
| evidence_recall@10 | Fraction of gold evidence matched (fuzzy) in top-10 |
| citation_precision | Fraction of citations marked SUPPORTED |
| citation_completeness | Fraction of claims with valid citations |
| page_accuracy (strict/lenient) | Citation page correctness (exact / +/-1) |
| calculation_accuracy | Input, formula, unit, result correctness |
| risk P/R/F1 | Risk detection precision, recall, F1 |
| task_success_rate | Fraction of tasks completed without error |
| tool_call_stats | Duration percentiles, duplicate/invalid rates |
| token_cost_stats | Token usage and cost percentiles |
| latency_stats | TTFT and E2E latency percentiles |
| report_adoption_rate | Human adoption (None if no human data) |
