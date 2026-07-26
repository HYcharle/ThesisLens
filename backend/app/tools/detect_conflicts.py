"""Detect conflicts tool - analyze evidence for contradictions."""

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class DetectConflictsInput(BaseModel):
    """Input parameters for conflict detection."""

    evidence_ids: list[str] | None = Field(default=None, description="Specific evidence/chunk IDs to check")
    document_ids: list[str] | None = Field(default=None, description="Check all evidence from these documents")
    check_types: list[Literal[
        "text_vs_table",
        "cross_year",
        "cross_document",
        "entity_unit_mismatch",
    ]] = Field(
        default=["text_vs_table", "cross_year", "cross_document", "entity_unit_mismatch"],
        description="Types of conflicts to check for",
    )


class DetectConflictsTool(BaseTool):
    """Detect contradictions and inconsistencies in evidence."""

    name = "detect_conflicts"
    description = (
        "Analyze evidence for contradictions: text vs table mismatches, "
        "cross-year inconsistencies, cross-document conflicts, and "
        "entity/unit mismatches. Returns identified conflicts with severity."
    )
    parameters = DetectConflictsInput

    async def execute(self, params: DetectConflictsInput, workspace_id: str, **kwargs: Any) -> dict:
        db_session = kwargs.get("db_session")
        if db_session is None:
            return {"conflicts": [], "note": "No database session available"}

        from sqlalchemy import select

        from app.models.document import DocumentChunk

        # Gather evidence chunks
        chunks = []
        if params.evidence_ids:
            stmt = select(DocumentChunk).where(DocumentChunk.id.in_(params.evidence_ids))
            result = await db_session.execute(stmt)
            chunks = list(result.scalars().all())
        elif params.document_ids:
            stmt = (
                select(DocumentChunk)
                .where(DocumentChunk.document_id.in_(params.document_ids))
                .limit(200)
            )
            result = await db_session.execute(stmt)
            chunks = list(result.scalars().all())

        if not chunks:
            return {"conflicts": [], "note": "No evidence found to analyze"}

        conflicts = []

        if "text_vs_table" in params.check_types:
            conflicts.extend(self._check_text_vs_table(chunks))

        if "cross_year" in params.check_types:
            conflicts.extend(self._check_cross_year(chunks))

        if "cross_document" in params.check_types:
            conflicts.extend(self._check_cross_document(chunks))

        if "entity_unit_mismatch" in params.check_types:
            conflicts.extend(self._check_unit_mismatch(chunks))

        return {"conflicts": conflicts}

    def _extract_numbers(self, text: str) -> list[dict]:
        """Extract numeric values with context from text."""
        # Match patterns like: 营业收入为1234.56万元
        pattern = r'([\u4e00-\u9fff\w]+)[为是达到]*\s*([\d,]+\.?\d*)\s*(万元|亿元|元|%|倍)?'
        matches = re.finditer(pattern, text)
        results = []
        for m in matches:
            try:
                value = float(m.group(2).replace(",", ""))
                results.append({
                    "label": m.group(1),
                    "value": value,
                    "unit": m.group(3) or "",
                    "full_match": m.group(0),
                })
            except (ValueError, AttributeError):
                continue
        return results

    def _check_text_vs_table(self, chunks: list) -> list[dict]:
        """Check for contradictions between text chunks and table chunks."""
        conflicts = []
        text_chunks = [c for c in chunks if c.chunk_type == "text"]
        table_chunks = [c for c in chunks if c.chunk_type == "table"]

        for text_chunk in text_chunks:
            text_numbers = self._extract_numbers(text_chunk.text)
            for table_chunk in table_chunks:
                if table_chunk.document_id != text_chunk.document_id:
                    continue
                table_numbers = self._extract_numbers(table_chunk.text)

                for tn in text_numbers:
                    for tbn in table_numbers:
                        if tn["label"] == tbn["label"] and tn["unit"] == tbn["unit"]:
                            if tn["value"] != 0 and abs(tn["value"] - tbn["value"]) / abs(tn["value"]) > 0.01:
                                conflicts.append({
                                    "type": "text_vs_table",
                                    "description": (
                                        f"Value mismatch for '{tn['label']}': "
                                        f"text says {tn['value']}{tn['unit']} but "
                                        f"table says {tbn['value']}{tbn['unit']}"
                                    ),
                                    "evidence_a": text_chunk.id,
                                    "evidence_b": table_chunk.id,
                                    "severity": "high" if abs(tn["value"] - tbn["value"]) / abs(tn["value"]) > 0.1 else "medium",
                                })
        return conflicts

    def _check_cross_year(self, chunks: list) -> list[dict]:
        """Check for inconsistencies when same metric appears in different year contexts."""
        conflicts = []
        # Group chunks by document
        by_doc: dict[str, list] = {}
        for chunk in chunks:
            by_doc.setdefault(chunk.document_id, []).append(chunk)

        for doc_id, doc_chunks in by_doc.items():
            # Look for same metric with different values in year-context
            metrics_found: dict[str, list[dict]] = {}
            for chunk in doc_chunks:
                numbers = self._extract_numbers(chunk.text)
                for num in numbers:
                    key = f"{num['label']}_{num['unit']}"
                    metrics_found.setdefault(key, []).append({
                        "value": num["value"],
                        "chunk_id": chunk.id,
                        "section": chunk.section_path or "",
                    })

            for key, occurrences in metrics_found.items():
                if len(occurrences) >= 2:
                    values = [o["value"] for o in occurrences]
                    if max(values) > 0 and (max(values) - min(values)) / max(values) > 0.5:
                        conflicts.append({
                            "type": "cross_year",
                            "description": (
                                f"Metric '{key}' has significantly different values "
                                f"({min(values)} vs {max(values)}) in different sections"
                            ),
                            "evidence_a": occurrences[0]["chunk_id"],
                            "evidence_b": occurrences[-1]["chunk_id"],
                            "severity": "medium",
                        })
        return conflicts

    def _check_cross_document(self, chunks: list) -> list[dict]:
        """Check for contradictions across different documents."""
        conflicts = []
        by_doc: dict[str, list] = {}
        for chunk in chunks:
            by_doc.setdefault(chunk.document_id, []).append(chunk)

        doc_ids = list(by_doc.keys())
        if len(doc_ids) < 2:
            return conflicts

        # Compare metrics across documents
        doc_metrics: dict[str, dict[str, list]] = {}
        for doc_id, doc_chunks in by_doc.items():
            doc_metrics[doc_id] = {}
            for chunk in doc_chunks:
                numbers = self._extract_numbers(chunk.text)
                for num in numbers:
                    key = f"{num['label']}_{num['unit']}"
                    doc_metrics[doc_id].setdefault(key, []).append({
                        "value": num["value"],
                        "chunk_id": chunk.id,
                    })

        # Cross-document comparison
        for i, doc_a in enumerate(doc_ids):
            for doc_b in doc_ids[i + 1:]:
                common_keys = set(doc_metrics[doc_a].keys()) & set(doc_metrics[doc_b].keys())
                for key in common_keys:
                    vals_a = [v["value"] for v in doc_metrics[doc_a][key]]
                    vals_b = [v["value"] for v in doc_metrics[doc_b][key]]
                    avg_a = sum(vals_a) / len(vals_a) if vals_a else 0
                    avg_b = sum(vals_b) / len(vals_b) if vals_b else 0

                    if avg_a != 0 and abs(avg_a - avg_b) / abs(avg_a) > 0.2:
                        conflicts.append({
                            "type": "cross_document",
                            "description": (
                                f"Metric '{key}' differs across documents: "
                                f"doc1 avg={avg_a:.2f}, doc2 avg={avg_b:.2f}"
                            ),
                            "evidence_a": doc_metrics[doc_a][key][0]["chunk_id"],
                            "evidence_b": doc_metrics[doc_b][key][0]["chunk_id"],
                            "severity": "medium",
                        })
        return conflicts

    def _check_unit_mismatch(self, chunks: list) -> list[dict]:
        """Check for entity/unit mismatches in evidence."""
        conflicts = []
        # Track metrics with different units
        metric_units: dict[str, list[dict]] = {}

        for chunk in chunks:
            numbers = self._extract_numbers(chunk.text)
            for num in numbers:
                if num["unit"]:
                    key = num["label"]
                    metric_units.setdefault(key, []).append({
                        "unit": num["unit"],
                        "value": num["value"],
                        "chunk_id": chunk.id,
                    })

        for label, entries in metric_units.items():
            units = set(e["unit"] for e in entries)
            if len(units) > 1:
                conflicts.append({
                    "type": "entity_unit_mismatch",
                    "description": (
                        f"Metric '{label}' appears with different units: {', '.join(units)}. "
                        f"Values may not be directly comparable."
                    ),
                    "evidence_a": entries[0]["chunk_id"],
                    "evidence_b": entries[-1]["chunk_id"],
                    "severity": "high",
                })
        return conflicts
