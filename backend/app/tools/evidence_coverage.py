"""Evidence coverage tool - check if evidence adequately covers a query."""

from typing import Any

from pydantic import BaseModel, Field

from app.tools.registry import BaseTool


class EvidenceCoverageInput(BaseModel):
    """Input parameters for evidence coverage analysis."""

    query: str = Field(description="The original query/question to check coverage for")
    evidence: list[dict] = Field(description="List of evidence items (each with at least 'text' and optionally 'chunk_id')")
    sub_questions: list[str] | None = Field(
        default=None,
        description="Pre-defined sub-questions to check. If not provided, will be derived from query.",
    )


class EvidenceCoverageTool(BaseTool):
    """Analyze whether collected evidence adequately covers all aspects of a query."""

    name = "evidence_coverage"
    description = (
        "Check if collected evidence adequately covers a query. Breaks the query into "
        "atomic sub-questions (if not provided) and checks each has supporting evidence. "
        "Returns coverage score and identifies gaps."
    )
    parameters = EvidenceCoverageInput

    async def execute(self, params: EvidenceCoverageInput, workspace_id: str, **kwargs: Any) -> dict:
        # Get or generate sub-questions
        sub_questions = params.sub_questions
        if not sub_questions:
            sub_questions = self._decompose_query(params.query)

        # Check coverage for each sub-question
        results = []
        covered_count = 0

        for question in sub_questions:
            coverage = self._check_coverage(question, params.evidence)
            results.append(coverage)
            if coverage["covered"]:
                covered_count += 1

        coverage_score = covered_count / len(sub_questions) if sub_questions else 0.0

        return {
            "sub_questions": results,
            "coverage_score": round(coverage_score, 3),
            "total_sub_questions": len(sub_questions),
            "covered_count": covered_count,
            "uncovered_count": len(sub_questions) - covered_count,
        }

    def _decompose_query(self, query: str) -> list[str]:
        """Break a query into atomic sub-questions using heuristics."""
        sub_questions = []

        # Split on common question separators
        separators = ["以及", "和", "与", "、", "；", "，并", "同时"]
        parts = [query]
        for sep in separators:
            new_parts = []
            for part in parts:
                new_parts.extend(part.split(sep))
            parts = new_parts

        # Filter meaningful parts
        for part in parts:
            part = part.strip()
            if len(part) >= 4:  # Minimum meaningful length
                sub_questions.append(part)

        # If no decomposition happened, use the original query
        if not sub_questions:
            sub_questions = [query]

        # Also check for common multi-part patterns
        # e.g., "X是多少？Y是多少？"
        if "？" in query or "?" in query:
            questions = query.replace("?", "？").split("？")
            questions = [q.strip() for q in questions if q.strip()]
            if len(questions) > 1:
                sub_questions = questions

        return sub_questions

    def _check_coverage(self, question: str, evidence: list[dict]) -> dict:
        """Check if a sub-question is covered by the evidence."""
        # Extract keywords from the question
        keywords = self._extract_keywords(question)

        matching_evidence_ids = []
        best_score = 0.0

        for item in evidence:
            text = item.get("text", "")
            chunk_id = item.get("chunk_id", item.get("id", ""))

            # Simple keyword matching score
            if not keywords:
                continue

            matched = sum(1 for kw in keywords if kw in text)
            score = matched / len(keywords)

            if score > 0.3:  # Threshold for "covered"
                matching_evidence_ids.append(chunk_id)
                best_score = max(best_score, score)

        covered = len(matching_evidence_ids) > 0 and best_score >= 0.3

        gap_description = ""
        if not covered:
            gap_description = f"No evidence found addressing: {question}"
            if keywords:
                gap_description += f" (missing keywords: {', '.join(keywords[:5])})"

        return {
            "question": question,
            "covered": covered,
            "evidence_ids": matching_evidence_ids,
            "gap_description": gap_description,
            "match_score": round(best_score, 3),
        }

    def _extract_keywords(self, text: str) -> list[str]:
        """Extract meaningful keywords from text (simple heuristic)."""
        # Remove common stop words and extract meaningful terms
        stop_words = {
            "的", "了", "是", "在", "和", "与", "或", "有", "被", "把",
            "什么", "多少", "如何", "怎么", "哪些", "是否", "请问",
            "the", "is", "are", "what", "how", "which", "a", "an",
        }

        # Simple tokenization for Chinese: extract 2-4 char segments
        keywords = []
        # Extract Chinese word-like segments (2-4 chars)
        import re
        # Match sequences of Chinese characters
        chinese_segments = re.findall(r'[\u4e00-\u9fff]{2,6}', text)
        for seg in chinese_segments:
            if seg not in stop_words and len(seg) >= 2:
                keywords.append(seg)

        # Also extract numbers and English terms
        numbers = re.findall(r'\d+\.?\d*', text)
        keywords.extend(numbers)

        english = re.findall(r'[a-zA-Z]{2,}', text)
        keywords.extend(w.lower() for w in english if w.lower() not in stop_words)

        return keywords[:10]  # Limit to top keywords
