"""Full-text search index using BM25 with jieba Chinese tokenization.

Builds an in-memory BM25 index from document chunks. Supports keyword search
with filtering by document_id, section, and year. Gracefully degrades when
jieba is unavailable (falls back to character n-gram tokenization).

Usage:
    from app.retrieval.fts import FTSIndex

    index = FTSIndex()
    index.build(chunks)
    results = index.search("营业收入同比增长", document_ids=["doc1"], limit=10)
"""
from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

try:
    import jieba
    import jieba.analyse

    _HAS_JIEBA = True
except ImportError:
    _HAS_JIEBA = False

# --- Tokenization ---

TERM_RE = re.compile(r"\d+(?:\.\d+)?%?|[A-Za-z][A-Za-z0-9_.-]{2,}|[\u4e00-\u9fff]{2,}")
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
YEAR_RE = re.compile(r"(?:19|20)\d{2}")


def tokenize(text: str) -> list[str]:
    """Tokenize text into terms for BM25 indexing.

    Uses jieba for Chinese word segmentation when available, otherwise
    falls back to character n-gram generation (2-4 grams).
    """
    tokens: list[str] = []

    if _HAS_JIEBA:
        # jieba segmentation for Chinese, regex for numbers/latin
        for segment in jieba.cut(text):
            segment = segment.strip()
            if not segment:
                continue
            if CJK_RE.fullmatch(segment):
                if len(segment) >= 2:
                    tokens.append(segment)
                # Also add bigrams for short segments to improve recall
                if len(segment) >= 3:
                    for i in range(len(segment) - 1):
                        tokens.append(segment[i : i + 2])
            elif re.fullmatch(r"\d+(?:\.\d+)?%?", segment):
                tokens.append(segment)
            elif re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{1,}", segment):
                tokens.append(segment.lower())
    else:
        # Fallback: regex-based tokenization with CJK n-grams
        for m in TERM_RE.finditer(text):
            term = m.group(0)
            if CJK_RE.fullmatch(term):
                # Generate n-grams for CJK (2-4 grams)
                for width in (2, 3, 4):
                    for i in range(len(term) - width + 1):
                        tokens.append(term[i : i + width])
                if len(term) <= 6:
                    tokens.append(term)
            else:
                tokens.append(term.lower())

    return tokens


def tokenize_query(text: str, max_terms: int = 64) -> list[str]:
    """Tokenize a query string, prioritizing distinctive terms.

    Numbers and proper nouns are prioritized over common vocabulary.
    """
    tokens = tokenize(text)
    if not tokens:
        return []

    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            unique.append(t)

    # Prioritize: numbers first, then longer CJK terms, then others
    def sort_key(term: str) -> tuple[int, int]:
        has_digit = 1 if re.search(r"\d", term) else 0
        length = len(term)
        return (-has_digit, -length)

    unique.sort(key=sort_key)
    return unique[:max_terms]


# --- Data Structures ---


@dataclass
class ChunkRecord:
    """A single chunk stored in the FTS index."""

    chunk_id: str
    document_id: str
    text: str
    page: int | None = None
    section_path: list[str] = field(default_factory=list)
    chunk_type: str = "paragraph"
    year: str | None = None
    domain: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """A single search result from the FTS index."""

    chunk_id: str
    document_id: str
    text: str
    score: float
    page: int | None = None
    section_path: list[str] = field(default_factory=list)
    chunk_type: str = "paragraph"
    method: str = "bm25"
    metadata: dict[str, Any] = field(default_factory=dict)


# --- BM25 Index ---


class FTSIndex:
    """In-memory BM25 full-text search index for document chunks.

    Supports:
    - Building index from chunk records
    - Keyword search with BM25 scoring
    - Filtering by document_id, section, year, domain
    - Character n-gram fuzzy matching as secondary signal
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._chunks: list[ChunkRecord] = []
        self._term_freqs: list[Counter] = []
        self._doc_lengths: list[int] = []
        self._avg_dl: float = 0.0
        self._df: Counter = Counter()
        self._doc_count: int = 0
        self._built: bool = False
        # Inverted index for fast lookup
        self._inverted: dict[str, list[int]] = {}

    @property
    def is_built(self) -> bool:
        return self._built

    @property
    def chunk_count(self) -> int:
        return self._doc_count

    def build(self, chunks: Sequence[dict[str, Any] | ChunkRecord]) -> None:
        """Build the BM25 index from a list of chunks.

        Each chunk should have at minimum: chunk_id, document_id, text.
        Optional fields: page, section_path, chunk_type, year, domain, metadata.
        """
        self._chunks = []
        self._term_freqs = []
        self._doc_lengths = []
        self._df = Counter()
        self._inverted = {}

        for chunk in chunks:
            if isinstance(chunk, dict):
                record = ChunkRecord(
                    chunk_id=str(chunk.get("chunk_id", "")),
                    document_id=str(chunk.get("document_id", chunk.get("doc_id", ""))),
                    text=chunk.get("text", ""),
                    page=chunk.get("page"),
                    section_path=chunk.get("section_path", []),
                    chunk_type=chunk.get("chunk_type", "paragraph"),
                    year=chunk.get("year"),
                    domain=chunk.get("domain"),
                    metadata=chunk.get("metadata", {}),
                )
            else:
                record = chunk

            self._chunks.append(record)
            tokens = tokenize(record.text)
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            self._doc_lengths.append(sum(tf.values()))

            # Update document frequency and inverted index
            idx = len(self._chunks) - 1
            for term in tf:
                self._df[term] += 1
                if term not in self._inverted:
                    self._inverted[term] = []
                self._inverted[term].append(idx)

        self._doc_count = len(self._chunks)
        self._avg_dl = (
            sum(self._doc_lengths) / max(1, self._doc_count) if self._doc_count > 0 else 0.0
        )
        self._built = True

    def _bm25_score(self, query_terms: list[str], doc_idx: int) -> float:
        """Compute BM25 score for a single document against query terms."""
        tf = self._term_freqs[doc_idx]
        doc_len = self._doc_lengths[doc_idx]
        score = 0.0

        for term in query_terms:
            if term not in tf:
                continue
            freq = tf[term]
            df = self._df.get(term, 0)
            # IDF with smoothing
            idf = math.log(1 + (self._doc_count - df + 0.5) / (df + 0.5))
            # BM25 TF normalization
            numerator = freq * (self.k1 + 1)
            denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / max(1, self._avg_dl))
            score += idf * numerator / denominator

        return score

    def _char_ngram_score(self, query: str, text: str, n: int = 3) -> float:
        """Character n-gram overlap score for fuzzy matching."""
        query_clean = re.sub(r"\s+", "", query)
        text_clean = re.sub(r"\s+", "", text[:1000])  # Limit text length for performance

        if len(query_clean) < n:
            return 1.0 if query_clean in text_clean else 0.0

        query_ngrams = {query_clean[i : i + n] for i in range(len(query_clean) - n + 1)}
        text_ngrams = {text_clean[i : i + n] for i in range(len(text_clean) - n + 1)}

        if not query_ngrams:
            return 0.0
        overlap = len(query_ngrams & text_ngrams)
        return overlap / len(query_ngrams)

    def search(
        self,
        query: str,
        *,
        document_ids: list[str] | None = None,
        section: str | None = None,
        year: str | None = None,
        domain: str | None = None,
        limit: int = 20,
        use_ngram_boost: bool = True,
    ) -> list[SearchResult]:
        """Search the index with BM25 scoring and optional filters.

        Args:
            query: Search query text.
            document_ids: Filter to specific document IDs.
            section: Filter by section path (substring match).
            year: Filter by year.
            domain: Filter by domain.
            limit: Maximum number of results.
            use_ngram_boost: Whether to add character n-gram fuzzy score.

        Returns:
            List of SearchResult sorted by descending score.
        """
        if not self._built or not self._chunks:
            return []

        query_terms = tokenize_query(query)
        if not query_terms:
            return []

        # Build candidate set using inverted index
        candidate_indices: set[int] = set()
        for term in query_terms:
            if term in self._inverted:
                candidate_indices.update(self._inverted[term])

        # If no candidates from inverted index, fall back to scanning all
        if not candidate_indices:
            candidate_indices = set(range(self._doc_count))

        # Apply filters
        doc_id_set = set(document_ids) if document_ids else None

        scored: list[tuple[float, int]] = []
        for idx in candidate_indices:
            chunk = self._chunks[idx]

            # Apply filters
            if doc_id_set and chunk.document_id not in doc_id_set:
                continue
            if year and chunk.year and chunk.year != year:
                continue
            if domain and chunk.domain and chunk.domain != domain:
                continue
            if section:
                section_text = " ".join(chunk.section_path)
                if section not in section_text and section not in chunk.text[:200]:
                    continue

            # BM25 score
            score = self._bm25_score(query_terms, idx)

            # N-gram fuzzy boost
            if use_ngram_boost and score > 0:
                ngram_score = self._char_ngram_score(query, chunk.text)
                score += ngram_score * 2.0

            # Exact phrase bonus
            query_compact = re.sub(r"\s+", "", query)
            if len(query_compact) >= 4 and query_compact in chunk.text:
                score += 8.0

            # Year match bonus
            query_years = set(YEAR_RE.findall(query))
            if query_years and query_years.intersection(YEAR_RE.findall(chunk.text)):
                score += 5.0

            # Number match bonus
            query_numbers = set(re.findall(r"\d+(?:\.\d+)?%?", query))
            if query_numbers:
                text_numbers = set(re.findall(r"\d+(?:\.\d+)?%?", chunk.text))
                num_overlap = query_numbers & text_numbers
                score += len(num_overlap) * 6.0

            if score > 0:
                scored.append((score, idx))

        # Sort by score descending
        scored.sort(key=lambda x: -x[0])

        # Build results
        results: list[SearchResult] = []
        for score, idx in scored[:limit]:
            chunk = self._chunks[idx]
            results.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    score=round(score, 4),
                    page=chunk.page,
                    section_path=chunk.section_path,
                    chunk_type=chunk.chunk_type,
                    method="bm25",
                    metadata=chunk.metadata,
                )
            )

        return results

    def search_multi_probe(
        self,
        probes: list[str],
        *,
        document_ids: list[str] | None = None,
        domain: str | None = None,
        per_probe_limit: int = 30,
        final_limit: int = 20,
    ) -> list[SearchResult]:
        """Search with multiple probe queries and merge results (RRF-style).

        Each probe is searched independently, then results are merged using
        reciprocal rank fusion to combine rankings.
        """
        if not probes:
            return []

        # Collect rankings from each probe
        all_rankings: list[list[SearchResult]] = []
        for probe in probes:
            results = self.search(
                probe,
                document_ids=document_ids,
                domain=domain,
                limit=per_probe_limit,
            )
            if results:
                all_rankings.append(results)

        if not all_rankings:
            return []

        # Reciprocal Rank Fusion
        k = 60  # RRF constant
        fused_scores: dict[str, float] = {}
        result_map: dict[str, SearchResult] = {}

        for ranking in all_rankings:
            for rank, result in enumerate(ranking):
                key = f"{result.document_id}::{result.chunk_id}"
                rrf_score = 1.0 / (k + rank + 1)
                fused_scores[key] = fused_scores.get(key, 0.0) + rrf_score
                # Keep the result with highest individual score
                if key not in result_map or result.score > result_map[key].score:
                    result_map[key] = result

        # Sort by fused score
        sorted_keys = sorted(fused_scores.keys(), key=lambda key: -fused_scores[key])

        results: list[SearchResult] = []
        for key in sorted_keys[:final_limit]:
            result = result_map[key]
            # Update score to fused score
            results.append(
                SearchResult(
                    chunk_id=result.chunk_id,
                    document_id=result.document_id,
                    text=result.text,
                    score=round(fused_scores[key], 6),
                    page=result.page,
                    section_path=result.section_path,
                    chunk_type=result.chunk_type,
                    method="bm25_rrf",
                    metadata=result.metadata,
                )
            )

        return results

    def get_document_ids(self) -> list[str]:
        """Get all unique document IDs in the index."""
        return list({chunk.document_id for chunk in self._chunks})

    def get_chunks_for_document(self, document_id: str) -> list[ChunkRecord]:
        """Get all chunks belonging to a specific document."""
        return [c for c in self._chunks if c.document_id == document_id]

    def get_chunk_by_id(self, document_id: str, chunk_id: str) -> ChunkRecord | None:
        """Get a specific chunk by document_id and chunk_id."""
        for c in self._chunks:
            if c.document_id == document_id and c.chunk_id == chunk_id:
                return c
        return None

    def get_adjacent_chunks(
        self, document_id: str, chunk_id: str, window: int = 1
    ) -> list[ChunkRecord]:
        """Get chunks adjacent to a given chunk (for context expansion)."""
        # Find the target chunk's position
        doc_chunks = [c for c in self._chunks if c.document_id == document_id]
        doc_chunks.sort(key=lambda c: int(c.chunk_id) if c.chunk_id.isdigit() else 0)

        target_idx = None
        for i, c in enumerate(doc_chunks):
            if c.chunk_id == chunk_id:
                target_idx = i
                break

        if target_idx is None:
            return []

        start = max(0, target_idx - window)
        end = min(len(doc_chunks), target_idx + window + 1)
        return doc_chunks[start:end]


# --- Async wrapper ---


async def async_search(
    index: FTSIndex,
    query: str,
    **kwargs: Any,
) -> list[SearchResult]:
    """Async wrapper for FTSIndex.search (runs in thread pool)."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: index.search(query, **kwargs))


async def async_build(
    index: FTSIndex,
    chunks: Sequence[dict[str, Any] | ChunkRecord],
) -> None:
    """Async wrapper for FTSIndex.build (runs in thread pool)."""
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, lambda: index.build(chunks))
