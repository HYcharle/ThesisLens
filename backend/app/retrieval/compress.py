"""Evidence compression and deduplication for retrieval results.

Removes duplicate chunks, compresses long evidence while preserving key
financial data, and maintains awareness of negation/condition/exception
patterns that are critical for correct interpretation.

Rules:
- Always keep: heading context (section_path), table headers, matched sentences
- Always keep: negation words, conditions, exceptions, units
- Keep adjacent sentences for context
- Never truncate mid-sentence or mid-table-row
- No model calls - pure rule-based compression

Usage:
    from app.retrieval.compress import compress_results, deduplicate_results

    compressed = compress_results(results, query="营业收入同比增长")
    deduped = deduplicate_results(results)
"""
from __future__ import annotations

import asyncio
import re
from typing import Any, Sequence

from .hybrid import RetrievalResult

# --- Critical Patterns ---

NEGATION_RE = re.compile(r"不[得能会可]|未[经能]|禁止|除外|不适用|免于|无需|不得|不应|不能|没有|非")
CONDITION_RE = re.compile(r"除[外了]|但[是书]|如果|若|当.*时|在.*情况下|前提|条件|除非|否则")
EXCEPTION_RE = re.compile(r"例外|除外|另有|特殊|特别|但是|不过|然而|却")
UNIT_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:%|百分点|元|万元|亿元|千元|百万元|股|倍|天|年|个月|月|日|次|人|件|项|户|笔|家|条|工作日)"
)
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")
YEAR_RE = re.compile(r"(?:19|20)\d{2}")


# --- Sentence Splitting ---


def _sentence_split(text: str) -> list[str]:
    """Split text into sentences preserving structure markers."""
    lines = text.splitlines()
    sentences: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # Keep structural markers as atomic units
        if stripped.startswith("[标题]") or stripped.startswith("[表格行]"):
            sentences.append(stripped)
        else:
            # Split by sentence-ending punctuation
            parts = re.split(r"(?<=[。！？；\n])", stripped)
            for part in parts:
                part = part.strip()
                if part:
                    sentences.append(part)
    return sentences


# --- Importance Scoring ---


def _sentence_importance(
    sentence: str,
    probe_terms: set[str],
    probe_numbers: set[str],
    probe_years: set[str],
) -> float:
    """Score sentence importance for retention during compression."""
    score = 0.0

    # Structural markers always important
    if sentence.startswith("[标题]"):
        score += 20.0
    if sentence.startswith("[表格行]"):
        score += 15.0

    # Negation/condition/exception are critical for correct interpretation
    if NEGATION_RE.search(sentence):
        score += 12.0
    if CONDITION_RE.search(sentence):
        score += 10.0
    if EXCEPTION_RE.search(sentence):
        score += 10.0

    # Number matches are critical for financial data
    sent_numbers = set(NUMBER_RE.findall(sentence))
    num_overlap = sent_numbers & probe_numbers
    score += len(num_overlap) * 10.0

    # Year matches
    sent_years = set(YEAR_RE.findall(sentence))
    year_overlap = sent_years & probe_years
    score += len(year_overlap) * 8.0

    # Unit presence (indicates quantitative data)
    if UNIT_RE.search(sentence):
        score += 5.0

    # Term overlap with query
    for term in probe_terms:
        if term in sentence:
            score += 3.0

    return score


# --- Core Compression ---


def compress_chunk_text(
    text: str,
    query: str,
    *,
    max_chars: int = 800,
    section_path: list[str] | None = None,
    chunk_type: str = "paragraph",
) -> str:
    """Compress a single chunk's text while preserving critical information.

    Strategy:
    1. Always keep section_path as prefix
    2. Always keep table headers
    3. Score sentences by importance
    4. Keep top sentences + adjacent context
    5. Never exceed max_chars
    6. Never truncate mid-sentence

    Args:
        text: The chunk text to compress.
        query: The original query (for relevance scoring).
        max_chars: Maximum characters in output.
        section_path: Section path for context prefix.
        chunk_type: Type of chunk (paragraph, table, heading, clause).

    Returns:
        Compressed text preserving critical information.
    """
    if len(text) <= max_chars:
        return text  # No compression needed

    # Build prefix from section path
    prefix = ""
    if section_path:
        prefix = "[路径] " + " > ".join(section_path[-3:]) + "\n"

    # Extract probe terms and numbers from query
    probe_terms = set(re.findall(r"[\u4e00-\u9fff]{2,}", query))
    probe_numbers = set(NUMBER_RE.findall(query))
    probe_years = set(YEAR_RE.findall(query))

    # For table chunks, keep header + relevant rows
    if chunk_type == "table":
        return _compress_table(text, prefix, probe_terms, probe_numbers, probe_years, max_chars)

    # For non-table chunks, sentence-level compression
    sentences = _sentence_split(text)
    if not sentences:
        return text[:max_chars]

    # Score all sentences
    scored = [
        (i, _sentence_importance(s, probe_terms, probe_numbers, probe_years), s)
        for i, s in enumerate(sentences)
    ]

    # Select top sentences by importance
    scored.sort(key=lambda x: -x[1])
    selected_indices: set[int] = set()
    total_chars = len(prefix)

    for idx, score, sent in scored:
        if score <= 0:
            break
        if total_chars + len(sent) > max_chars:
            continue
        selected_indices.add(idx)
        total_chars += len(sent)
        # Add adjacent sentences for context (if space allows)
        for neighbor in (idx - 1, idx + 1):
            if 0 <= neighbor < len(sentences) and neighbor not in selected_indices:
                if total_chars + len(sentences[neighbor]) <= max_chars:
                    selected_indices.add(neighbor)
                    total_chars += len(sentences[neighbor])

    # Reconstruct in original order
    if selected_indices:
        kept_sentences = [sentences[i] for i in sorted(selected_indices)]
        result = prefix + "\n".join(kept_sentences)
        if result.strip():
            return result

    # Fallback: truncate at sentence boundary
    fallback: list[str] = []
    total = len(prefix)
    for s in sentences:
        if total + len(s) > max_chars:
            break
        fallback.append(s)
        total += len(s)
    return prefix + "\n".join(fallback) if fallback else text[:max_chars]


def _compress_table(
    text: str,
    prefix: str,
    probe_terms: set[str],
    probe_numbers: set[str],
    probe_years: set[str],
    max_chars: int,
) -> str:
    """Compress table content: keep header + relevant rows."""
    lines = text.splitlines()
    kept: list[str] = []
    total = len(prefix)

    # Always keep first line (likely header)
    if lines:
        kept.append(lines[0])
        total += len(lines[0]) + 1

    # Score and keep relevant rows
    for line in lines[1:]:
        if not line.strip():
            continue
        score = _sentence_importance(line, probe_terms, probe_numbers, probe_years)
        if score > 3 and total + len(line) + 1 <= max_chars:
            kept.append(line)
            total += len(line) + 1

    result = prefix + "\n".join(kept)
    if len(result) > max_chars:
        # Truncate at last complete line
        result_lines = result.split("\n")
        truncated: list[str] = []
        running = 0
        for line in result_lines:
            if running + len(line) + 1 > max_chars:
                break
            truncated.append(line)
            running += len(line) + 1
        result = "\n".join(truncated)

    return result


# --- Batch Compression ---


def compress_results(
    results: Sequence[RetrievalResult],
    query: str,
    *,
    max_per_chunk: int = 800,
    max_total_chars: int = 8000,
) -> list[RetrievalResult]:
    """Compress a list of retrieval results.

    Preserves:
    - Section path context
    - Table headers
    - Matched sentences with numbers/units
    - Negation, conditions, exceptions
    - Adjacent context sentences

    Args:
        results: List of RetrievalResult to compress.
        query: Original query for relevance scoring.
        max_per_chunk: Maximum characters per chunk.
        max_total_chars: Maximum total characters across all results.

    Returns:
        List of RetrievalResult with compressed text.
    """
    if not results:
        return []

    # First pass: compress each chunk individually
    compressed: list[RetrievalResult] = []
    for result in results:
        # Clean text: remove internal structural markers
        text = result.text
        text = re.sub(r"\[下页开头\]\s*", "", text)
        text = re.sub(r"\[上页末尾\]\s*", "", text)
        text = re.sub(r"\[本页\]\s*", "", text)
        text = text.strip()

        compressed_text = compress_chunk_text(
            text,
            query,
            max_chars=max_per_chunk,
            section_path=result.section_path,
            chunk_type=result.chunk_type,
        )

        compressed.append(
            RetrievalResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                text=compressed_text,
                score=result.score,
                page=result.page,
                section_path=result.section_path,
                method=result.method,
                chunk_type=result.chunk_type,
                domain=result.domain,
                metadata=result.metadata,
            )
        )

    # Second pass: global budget enforcement
    total_chars = sum(len(c.text) for c in compressed)
    if total_chars <= max_total_chars:
        return compressed

    # Sort by relevance score (keep most relevant)
    compressed.sort(key=lambda c: -c.score)

    # Trim to budget
    budgeted: list[RetrievalResult] = []
    budget = max_total_chars
    for c in compressed:
        if budget <= 0:
            break
        if len(c.text) <= budget:
            budgeted.append(c)
            budget -= len(c.text)
        else:
            # Truncate this chunk to fit remaining budget
            if budget > 100:
                truncated_text = c.text[:budget]
                # Try to end at sentence boundary
                last_period = truncated_text.rfind("。")
                if last_period > budget * 0.5:
                    truncated_text = truncated_text[: last_period + 1]
                budgeted.append(
                    RetrievalResult(
                        chunk_id=c.chunk_id,
                        document_id=c.document_id,
                        text=truncated_text,
                        score=c.score,
                        page=c.page,
                        section_path=c.section_path,
                        method=c.method,
                        chunk_type=c.chunk_type,
                        domain=c.domain,
                        metadata=c.metadata,
                    )
                )
            budget = 0

    return budgeted


# --- Deduplication ---


def deduplicate_results(
    results: Sequence[RetrievalResult],
    *,
    text_similarity_threshold: float = 0.8,
) -> list[RetrievalResult]:
    """Remove duplicate and near-duplicate chunks from results.

    Deduplication strategies:
    1. Exact (document_id, chunk_id) dedup
    2. Text prefix dedup (same first 200 chars)
    3. High-overlap detection (shared content > threshold)

    Args:
        results: List of RetrievalResult to deduplicate.
        text_similarity_threshold: Jaccard similarity threshold for near-dup detection.

    Returns:
        Deduplicated list preserving highest-scored duplicates.
    """
    if not results:
        return []

    # Sort by score descending (keep best version of duplicates)
    sorted_results = sorted(results, key=lambda r: -r.score)

    seen_keys: set[str] = set()
    seen_prefixes: set[str] = set()
    kept_texts: list[set[str]] = []  # Character trigram sets for overlap detection
    deduped: list[RetrievalResult] = []

    for result in sorted_results:
        # 1. Exact key dedup
        key = f"{result.document_id}::{result.chunk_id}"
        if key in seen_keys:
            continue

        # 2. Text prefix dedup
        text_norm = re.sub(r"\s+", "", result.text)
        prefix = text_norm[:200]
        if prefix in seen_prefixes:
            continue

        # 3. Near-duplicate detection via character trigram overlap
        if _is_near_duplicate(text_norm, kept_texts, text_similarity_threshold):
            continue

        # Keep this result
        seen_keys.add(key)
        seen_prefixes.add(prefix)
        trigrams = _char_trigrams(text_norm[:500])
        kept_texts.append(trigrams)
        deduped.append(result)

    return deduped


def _char_trigrams(text: str) -> set[str]:
    """Generate character trigram set for similarity comparison."""
    if len(text) < 3:
        return {text}
    return {text[i : i + 3] for i in range(len(text) - 2)}


def _is_near_duplicate(
    text_norm: str,
    existing_texts: list[set[str]],
    threshold: float,
) -> bool:
    """Check if text is a near-duplicate of any existing text."""
    if not existing_texts:
        return False

    new_trigrams = _char_trigrams(text_norm[:500])
    if not new_trigrams:
        return False

    for existing in existing_texts:
        if not existing:
            continue
        intersection = len(new_trigrams & existing)
        union = len(new_trigrams | existing)
        if union > 0 and intersection / union >= threshold:
            return True

    return False


# --- Combined Pipeline ---


def compress_and_dedup(
    results: Sequence[RetrievalResult],
    query: str,
    *,
    max_per_chunk: int = 800,
    max_total_chars: int = 8000,
    similarity_threshold: float = 0.8,
) -> list[RetrievalResult]:
    """Combined compression and deduplication pipeline.

    Order: dedup first (remove redundant chunks), then compress (reduce size).

    Args:
        results: Raw retrieval results.
        query: Original query for relevance scoring.
        max_per_chunk: Max chars per chunk after compression.
        max_total_chars: Max total chars across all results.
        similarity_threshold: Near-duplicate detection threshold.

    Returns:
        Compressed and deduplicated results.
    """
    # Dedup first to avoid compressing duplicates
    deduped = deduplicate_results(results, text_similarity_threshold=similarity_threshold)
    # Then compress
    compressed = compress_results(
        deduped, query, max_per_chunk=max_per_chunk, max_total_chars=max_total_chars
    )
    return compressed


# --- Async Wrappers ---


async def async_compress_results(
    results: Sequence[RetrievalResult],
    query: str,
    **kwargs: Any,
) -> list[RetrievalResult]:
    """Async wrapper for compress_results."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, lambda: compress_results(results, query, **kwargs)
    )


async def async_compress_and_dedup(
    results: Sequence[RetrievalResult],
    query: str,
    **kwargs: Any,
) -> list[RetrievalResult]:
    """Async wrapper for compress_and_dedup."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, lambda: compress_and_dedup(results, query, **kwargs)
    )
