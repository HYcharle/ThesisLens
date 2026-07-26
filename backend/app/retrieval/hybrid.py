"""Hybrid retrieval orchestrator for FinScope.

Flow: query parsing -> document-level recall -> keyword + (optional vector)
parallel retrieval -> merge -> domain rule weighting -> parent section
expansion -> dedup + budget control.

Domain rules preserved from competition code:
- Regulation name exact matching with parent-doc propagation
- Entity-year binding (same entity + same year documents preferred)
- Section structure recall (sibling/parent context expansion)
- Financial report year pairing
- Domain profiles (insurance, regulation, research, bond, financial_report)
- Cover page / key numeric value detection

Graceful degradation: if Embedding API is not configured, the system works
with FTS + domain rules only.

Usage:
    from app.retrieval.hybrid import HybridRetriever, RetrievalResult

    retriever = HybridRetriever()
    retriever.load_documents(chunks)
    results = retriever.retrieve("比亚迪2023年营业收入是多少？")
"""
from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .fts import FTSIndex, SearchResult, tokenize
from .query_parser import QueryIntent, parse_query

# --- Data Structures ---


@dataclass
class RetrievalResult:
    """A single retrieval result with full metadata."""

    chunk_id: str
    document_id: str
    text: str
    score: float
    page: int | None = None
    section_path: list[str] = field(default_factory=list)
    method: str = "bm25"  # bm25, vector, hybrid, expansion
    chunk_type: str = "paragraph"
    domain: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "text": self.text,
            "score": self.score,
            "page": self.page,
            "section_path": self.section_path,
            "method": self.method,
            "chunk_type": self.chunk_type,
            "domain": self.domain,
            "metadata": self.metadata,
        }


@dataclass
class DocumentProfile:
    """Metadata profile for a document used in Stage 1 ranking."""

    document_id: str
    domain: str | None = None
    entities: set[str] = field(default_factory=set)
    years: set[str] = field(default_factory=set)
    title: str = ""
    regulation_name: str = ""
    profile_text: str = ""
    chunk_count: int = 0
    cover_text: str = ""  # First few chunks (cover page)
    parent_id: str | None = None  # For attachments


@dataclass
class RetrievalConfig:
    """Configuration for the hybrid retriever."""

    # Budget controls
    max_candidate_docs: int = 24
    max_results: int = 20
    max_chars_per_result: int = 2000
    max_total_chars: int = 12000

    # Scoring weights
    entity_weight: float = 100.0
    year_weight: float = 40.0
    regulation_weight: float = 200.0
    term_weight: float = 2.0
    title_weight: float = 5.0

    # Domain-specific budgets
    primary_doc_budget: dict[str, int] = field(default_factory=lambda: {
        "financial_report": 4,
        "insurance": 4,
        "regulation": 8,
        "research": 6,
        "bond": 4,
    })

    # Expansion settings
    expand_sections: bool = True
    expand_adjacent_chunks: bool = True
    adjacent_window: int = 1

    # Vector search settings
    use_vector_search: bool = False
    vector_weight: float = 0.3
    bm25_weight: float = 0.7


# --- Domain Profiles ---

# Generic aliases that should not be used for entity matching
GENERIC_ALIASES = {"公司", "本公司", "本集团", "集团", "本行", "本报告", "报告期"}

# Stopwords for regulatory term matching
REGULATORY_STOPWORDS = {
    "应当", "正确", "错误", "下列", "说法", "关于", "根据", "规定",
    "以下", "可以", "不得", "进行", "通过", "对于", "按照", "依照",
}


# --- Document Catalog (Stage 1) ---


class DocumentCatalog:
    """Document-level metadata catalog for Stage 1 retrieval.

    Ranks documents by entity, year, type, title, and regulation name match.
    """

    def __init__(self):
        self.profiles: dict[str, DocumentProfile] = {}

    def build(self, chunks: Sequence[dict[str, Any]]) -> None:
        """Build document profiles from chunks."""
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for chunk in chunks:
            doc_id = str(chunk.get("document_id", chunk.get("doc_id", "")))
            grouped[doc_id].append(chunk)

        for doc_id, doc_chunks in grouped.items():
            # Sort by chunk_id
            doc_chunks.sort(key=lambda c: int(c.get("chunk_id", 0)) if str(c.get("chunk_id", "")).isdigit() else 0)

            # Build profile from first N chunks
            profile_chunks = doc_chunks[:12]
            profile_text = " ".join(c.get("text", "")[:500] for c in profile_chunks)
            cover_text = " ".join(c.get("text", "") for c in doc_chunks[:5])[:8000]

            # Extract entities
            entities = self._extract_entities(profile_text)

            # Extract years
            years = set(re.findall(r"(?:19|20)\d{2}", profile_text))

            # Extract title
            title = ""
            for c in doc_chunks[:3]:
                if c.get("chunk_type") == "heading":
                    title = c.get("text", "")[:60]
                    break
            if not title:
                title = doc_chunks[0].get("text", "")[:60] if doc_chunks else ""

            # Extract regulation name
            regulation_name = self._extract_regulation_name(doc_id, title, profile_text)

            # Detect domain
            domain = doc_chunks[0].get("domain") if doc_chunks else None

            # Detect parent (for attachments)
            parent_id = self._detect_parent(doc_id)

            self.profiles[doc_id] = DocumentProfile(
                document_id=doc_id,
                domain=domain,
                entities=entities,
                years=years,
                title=title,
                regulation_name=regulation_name,
                profile_text=profile_text[:5000],
                chunk_count=len(doc_chunks),
                cover_text=cover_text,
                parent_id=parent_id,
            )

        # Post-process: propagate regulation names from parent to attachments
        self._propagate_regulation_names()

    @staticmethod
    def _extract_entities(text: str) -> set[str]:
        """Extract entity names from profile text."""
        entities: set[str] = set()

        # Full company names
        for m in re.finditer(
            r"[\u4e00-\u9fff]{2,20}(?:股份有限公司|集团有限公司|有限公司|集团|银行|保险|证券)",
            text,
        ):
            entities.add(m.group(0))

        # Short names
        for m in re.finditer(
            r"([\u4e00-\u9fff]{2,8})(?:股份|集团|公司|银行|保险|证券)",
            text,
        ):
            short = m.group(1)
            if 2 <= len(short) <= 10:
                entities.add(short)

        # Insurance product names
        for m in re.finditer(
            r"([\u4e00-\u9fff]{2,12}(?:保险|年金|医疗|意外险|责任险|寿险|养老))",
            text,
        ):
            pname = m.group(1)
            if len(pname) >= 4:
                entities.add(pname)

        # Aliases from definition tables (年度报告释义)
        for left in re.findall(
            r"([^\n|]{2,80}?)\s+(?:指|系指)\s+[\u4e00-\u9fff]{2,30}(?:股份有限公司|集团有限公司|有限公司)",
            text,
        ):
            left = re.sub(r"^.*?(?:\[表格行\]|\[下页开头\]|\[本页\])", "", left)
            for alias in re.split(r"[、，,/]|或者|或", left):
                alias = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", alias)
                if 2 <= len(alias) <= 12 and alias not in GENERIC_ALIASES:
                    entities.add(alias)

        return entities

    @staticmethod
    def _extract_regulation_name(doc_id: str, title: str, profile_text: str) -> str:
        """Extract regulation/law name from document metadata."""
        # From title: 《...》
        m = re.search(r"《([^》]{4,60})》", title)
        if m:
            return m.group(1)

        # From doc_id: Chinese parentheses
        m = re.search(r"[（(]([^）)]{4,60})[）)]", doc_id)
        if m:
            return m.group(1)

        # From doc_id: last segment if Chinese
        parts = doc_id.split("_")
        if len(parts) >= 2 and any("\u4e00" <= c <= "\u9fff" for c in parts[-1]):
            if len(parts[-1]) >= 4:
                return parts[-1]

        # From profile text: 《...》
        m = re.search(r"《([^》]{4,60})》", profile_text[:1000])
        if m:
            return m.group(1)

        return ""

    @staticmethod
    def _detect_parent(doc_id: str) -> str | None:
        """Detect parent document ID for attachments."""
        m = re.match(r"^(.+?)_att\d+$", doc_id)
        if m:
            return m.group(1)
        return None

    def _propagate_regulation_names(self) -> None:
        """Propagate regulation names from parent docs to attachments."""
        for doc_id, profile in self.profiles.items():
            if profile.parent_id and not profile.regulation_name:
                parent = self.profiles.get(profile.parent_id)
                if parent and parent.regulation_name:
                    profile.regulation_name = parent.regulation_name

    def rank_documents(
        self,
        intent: QueryIntent,
        budget: int = 24,
    ) -> list[str]:
        """Stage 1: Rank documents by relevance to query intent.

        Uses entity matching, year binding, regulation name matching,
        and term overlap to score documents.
        """
        query_text = intent.raw_query
        query_entities = set(intent.entities)
        query_years = set(intent.years)
        query_terms = set(tokenize(query_text))
        query_cjk_phrases = set(re.findall(r"[\u4e00-\u9fff]{4,}", query_text))

        scores: dict[str, float] = {}

        for doc_id, profile in self.profiles.items():
            score = 0.0

            # --- Entity matching (strongest signal) ---
            entity_overlap = query_entities & profile.entities
            score += len(entity_overlap) * 100.0

            # Partial entity match (substring)
            for qe in query_entities:
                for de in profile.entities:
                    if qe != de and (qe in de or de in qe):
                        score += 30.0

            # Bare name match: query mentions short name in doc entities
            bare_names = re.findall(r"[\u4e00-\u9fff]{2,6}", query_text)
            for name in bare_names:
                if len(name) < 3:
                    continue
                for de in profile.entities:
                    if name in de:
                        score += 50.0
                        break

            # --- Regulation name matching ---
            reg_name = profile.regulation_name
            if reg_name and len(reg_name) >= 4:
                if reg_name in query_text:
                    score += 200.0
                else:
                    # Partial regulation name match
                    reg_phrases = re.findall(r"[\u4e00-\u9fff]{4,}", reg_name)
                    for phrase in reg_phrases:
                        if phrase in query_text:
                            score += 60.0
                    # Keyword overlap
                    reg_keywords = re.findall(r"[\u4e00-\u9fff]{2,3}", reg_name)
                    kw_hits = sum(1 for kw in reg_keywords if kw in query_text)
                    if reg_keywords:
                        score += (kw_hits / len(reg_keywords)) * 40.0

            # --- Entity-year binding ---
            # Documents matching both entity AND year get strong boost
            if entity_overlap and query_years:
                year_overlap = query_years & profile.years
                if year_overlap:
                    # Entity + year co-occurrence: very strong signal
                    score += len(entity_overlap) * len(year_overlap) * 80.0
                    # Proximity bonus: entity and year close together in query
                    query_compact = re.sub(r"\s+", "", query_text)
                    for entity in entity_overlap:
                        for year in year_overlap:
                            for em in re.finditer(re.escape(entity), query_compact):
                                for ym in re.finditer(year, query_compact):
                                    distance = abs(em.start() - ym.start())
                                    score += 500.0 / (1 + distance)

            # --- Year match (standalone) ---
            year_overlap = query_years & profile.years
            score += len(year_overlap) * 40.0

            # --- Term overlap ---
            profile_terms = set(tokenize(profile.profile_text))
            term_overlap = query_terms & profile_terms
            term_weight = 4.0 if profile.domain == "regulation" else 2.0
            score += len(term_overlap) * term_weight

            # --- Title match ---
            title_terms = set(tokenize(profile.title))
            title_overlap = query_terms & title_terms
            score += len(title_overlap) * 5.0

            # --- Regulatory profile CJK phrase matching ---
            if profile.domain == "regulation":
                for phrase in query_cjk_phrases:
                    if len(phrase) >= 4 and phrase in profile.profile_text:
                        score += 15.0
                # Short regulatory topic terms
                query_short = set(re.findall(r"[\u4e00-\u9fff]{2,3}", query_text))
                relevant = query_short - REGULATORY_STOPWORDS
                profile_short = set(re.findall(r"[\u4e00-\u9fff]{2,3}", profile.profile_text))
                short_overlap = relevant & profile_short
                if relevant:
                    coverage = len(short_overlap) / min(len(relevant), 20)
                    score += coverage * 50.0

            scores[doc_id] = score

        # Rank and select top documents
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        result = [doc_id for doc_id, _ in ranked[:budget]]

        # --- Parent-child expansion ---
        result = self._expand_parent_child(result)

        return result[:budget + 8]

    def _expand_parent_child(self, doc_ids: list[str]) -> list[str]:
        """Expand document list with parent/attachment relationships."""
        expanded = list(doc_ids)
        result_set = set(doc_ids)

        for doc_id in doc_ids:
            # If parent is selected, add attachments
            for suffix in ("_att1", "_att2", "_att3", "_att4"):
                att_id = doc_id + suffix
                if att_id in self.profiles and att_id not in result_set:
                    expanded.append(att_id)
                    result_set.add(att_id)

            # If attachment is selected, ensure parent is included
            profile = self.profiles.get(doc_id)
            if profile and profile.parent_id:
                if profile.parent_id in self.profiles and profile.parent_id not in result_set:
                    expanded.append(profile.parent_id)
                    result_set.add(profile.parent_id)

        return expanded


# --- Hybrid Retriever ---


class HybridRetriever:
    """Main hybrid retrieval orchestrator.

    Combines BM25 full-text search with optional vector search and
    domain-specific rules for financial document retrieval.

    The system works in two stages:
    1. Document-level recall: rank documents by entity/year/regulation match
    2. Chunk-level retrieval: BM25 + optional vector search within candidates

    Domain rules applied post-retrieval:
    - Regulation name exact matching with parent-doc propagation
    - Entity-year binding
    - Section structure expansion
    - Financial report year pairing
    - Cover page / key numeric value detection
    """

    def __init__(self, config: RetrievalConfig | None = None):
        self.config = config or RetrievalConfig()
        self.catalog = DocumentCatalog()
        self.fts_index = FTSIndex()
        self._chunks_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._all_chunks: list[dict[str, Any]] = []
        self._vector_search_fn: Callable | None = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def set_vector_search(self, fn: Callable) -> None:
        """Set an optional vector search function.

        The function signature should be:
            fn(query: str, document_ids: list[str] | None, limit: int) -> list[SearchResult]

        If not set, retrieval uses FTS + domain rules only.
        """
        self._vector_search_fn = fn
        self.config.use_vector_search = True

    def load_documents(self, chunks: Sequence[dict[str, Any]]) -> None:
        """Load document chunks and build indices.

        Each chunk should have: chunk_id, document_id (or doc_id), text.
        Optional: page, section_path, chunk_type, year, domain, metadata.
        """
        self._all_chunks = list(chunks)
        self._chunks_by_doc = defaultdict(list)
        for chunk in self._all_chunks:
            doc_id = str(chunk.get("document_id", chunk.get("doc_id", "")))
            self._chunks_by_doc[doc_id].append(chunk)

        # Build document catalog (Stage 1)
        self.catalog.build(self._all_chunks)

        # Build FTS index (Stage 2)
        self.fts_index.build(self._all_chunks)

        self._loaded = True

    def retrieve(
        self,
        query: str,
        *,
        domain: str | None = None,
        document_ids: list[str] | None = None,
        limit: int | None = None,
        intent: QueryIntent | None = None,
    ) -> list[RetrievalResult]:
        """Main retrieval entry point.

        Args:
            query: User's natural language query.
            domain: Optional domain filter.
            document_ids: Optional pre-filtered document IDs (skips Stage 1).
            limit: Override max results.
            intent: Pre-parsed query intent (avoids re-parsing).

        Returns:
            List of RetrievalResult sorted by relevance.
        """
        if not self._loaded:
            return []

        max_results = limit or self.config.max_results

        # Step 1: Parse query
        if intent is None:
            intent = parse_query(query)
        if domain:
            intent.domain_hint = domain

        # Step 2: Document-level recall (Stage 1)
        if document_ids:
            candidate_docs = document_ids
        else:
            candidate_docs = self.catalog.rank_documents(
                intent, budget=self.config.max_candidate_docs
            )

        if not candidate_docs:
            # Fallback: use all documents
            candidate_docs = self.fts_index.get_document_ids()

        # Step 3: Chunk-level retrieval (Stage 2)
        # 3a: BM25 multi-probe search
        probes = intent.probes if intent.probes else [query]
        bm25_results = self.fts_index.search_multi_probe(
            probes,
            document_ids=candidate_docs,
            domain=domain,
            per_probe_limit=40,
            final_limit=max_results * 2,
        )

        # 3b: Optional vector search
        vector_results: list[SearchResult] = []
        if self.config.use_vector_search and self._vector_search_fn:
            try:
                vector_results = self._vector_search_fn(
                    query, candidate_docs, max_results * 2
                )
            except Exception:
                vector_results = []

        # Step 4: Merge results
        merged = self._merge_results(bm25_results, vector_results)

        # Step 5: Apply domain rule weighting
        merged = self._apply_domain_rules(merged, intent, candidate_docs)

        # Step 6: Section expansion
        if self.config.expand_sections:
            merged = self._expand_sections(merged, candidate_docs)

        # Step 7: Dedup + budget control
        results = self._dedup_and_budget(merged, max_results)

        return results

    async def retrieve_async(
        self,
        query: str,
        **kwargs: Any,
    ) -> list[RetrievalResult]:
        """Async wrapper for retrieve (runs in thread pool)."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.retrieve(query, **kwargs))

    # --- Internal Methods ---

    def _merge_results(
        self,
        bm25_results: list[SearchResult],
        vector_results: list[SearchResult],
    ) -> list[RetrievalResult]:
        """Merge BM25 and vector results using weighted score fusion."""
        result_map: dict[str, RetrievalResult] = {}

        # Add BM25 results
        for r in bm25_results:
            key = f"{r.document_id}::{r.chunk_id}"
            score = r.score * self.config.bm25_weight
            result_map[key] = RetrievalResult(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                text=r.text,
                score=score,
                page=r.page,
                section_path=r.section_path,
                method="bm25",
                chunk_type=r.chunk_type,
                metadata=r.metadata,
            )

        # Add/merge vector results
        if vector_results:
            for r in vector_results:
                key = f"{r.document_id}::{r.chunk_id}"
                vector_score = r.score * self.config.vector_weight
                if key in result_map:
                    # Boost existing result
                    result_map[key].score += vector_score
                    result_map[key].method = "hybrid"
                else:
                    result_map[key] = RetrievalResult(
                        chunk_id=r.chunk_id,
                        document_id=r.document_id,
                        text=r.text,
                        score=vector_score,
                        page=r.page,
                        section_path=r.section_path,
                        method="vector",
                        chunk_type=r.chunk_type,
                        metadata=r.metadata,
                    )

        # Sort by score
        results = sorted(result_map.values(), key=lambda r: -r.score)
        return results

    def _apply_domain_rules(
        self,
        results: list[RetrievalResult],
        intent: QueryIntent,
        candidate_docs: list[str],
    ) -> list[RetrievalResult]:
        """Apply domain-specific weighting rules to retrieval results."""
        query_text = intent.raw_query
        query_years = set(intent.years)
        query_entities = set(intent.entities)

        for result in results:
            boost = 0.0
            profile = self.catalog.profiles.get(result.document_id)

            # --- Rule 1: Regulation name exact matching ---
            if profile and profile.regulation_name:
                reg_name = profile.regulation_name
                if reg_name in query_text:
                    boost += 15.0
                # Check if regulation name appears in chunk text
                if reg_name in result.text:
                    boost += 10.0

            # --- Rule 2: Entity-year binding ---
            if profile and query_entities and query_years:
                entity_match = bool(query_entities & profile.entities)
                year_match = bool(query_years & profile.years)
                if entity_match and year_match:
                    boost += 12.0
                # Check entity + year co-occurrence in chunk text
                text_years = set(re.findall(r"(?:19|20)\d{2}", result.text))
                if query_entities and text_years & query_years:
                    for entity in query_entities:
                        if entity in result.text:
                            boost += 8.0
                            break

            # --- Rule 3: Financial report year pairing ---
            if profile and profile.domain == "financial_report" and query_years:
                # Prefer documents whose year matches query year
                doc_years = profile.years
                if doc_years & query_years:
                    boost += 6.0
                # Year pairing: if query mentions two years, prefer docs with both
                if len(query_years) >= 2 and len(doc_years & query_years) >= 2:
                    boost += 10.0

            # --- Rule 4: Cover page / key numeric detection ---
            if profile and result.chunk_id in ("0", "1", "2"):
                # Cover page chunks get slight boost for factual queries
                if intent.intent_type.value in ("factual", "calculation"):
                    boost += 3.0

            # Key numeric value detection: chunks with numbers matching query
            query_numbers = set(intent.numbers)
            if query_numbers:
                text_numbers = set(re.findall(r"\d+(?:\.\d+)?%?", result.text))
                num_match = query_numbers & text_numbers
                if num_match:
                    boost += len(num_match) * 5.0

            # --- Rule 5: Domain profile boosting ---
            if profile:
                domain = profile.domain
                if domain == "insurance":
                    # Insurance: boost chunks with product-specific terms
                    if any(kw in result.text for kw in ("保险责任", "责任免除", "等待期", "现金价值")):
                        boost += 4.0
                elif domain == "regulation":
                    # Regulation: boost clause-type chunks
                    if result.chunk_type == "clause":
                        boost += 5.0
                    # Boost chunks with deadline/condition language
                    if re.search(r"\d+个工作日|之日起|施行|废止", result.text):
                        boost += 3.0
                elif domain == "bond":
                    # Bond: boost cover page info (issuer, amount, rating)
                    if any(kw in result.text for kw in ("发行金额", "票面利率", "信用评级", "发行人")):
                        boost += 4.0

            # --- Rule 6: Section path relevance ---
            if result.section_path:
                section_text = " ".join(result.section_path)
                query_terms = set(re.findall(r"[\u4e00-\u9fff]{2,}", query_text))
                section_matches = sum(1 for t in query_terms if t in section_text)
                boost += section_matches * 2.0

            result.score += boost

        # Re-sort after boosting
        results.sort(key=lambda r: -r.score)
        return results

    def _expand_sections(
        self,
        results: list[RetrievalResult],
        candidate_docs: list[str],
    ) -> list[RetrievalResult]:
        """Expand results with sibling/parent section context.

        If a section matches, include sibling and parent context chunks
        to provide structural continuity.
        """
        expanded = list(results)
        seen_keys = {f"{r.document_id}::{r.chunk_id}" for r in results}
        expansion_budget = min(6, self.config.max_results // 3)
        expansions_added = 0

        for result in results:
            if expansions_added >= expansion_budget:
                break

            # Only expand heading chunks or chunks with section paths
            should_expand = (
                result.chunk_type == "heading"
                or (result.section_path and len(result.section_path) > 0)
            )
            if not should_expand:
                continue

            # Get adjacent chunks for context
            if self.config.expand_adjacent_chunks:
                adjacent = self.fts_index.get_adjacent_chunks(
                    result.document_id,
                    result.chunk_id,
                    window=self.config.adjacent_window,
                )
                for adj_chunk in adjacent:
                    key = f"{adj_chunk.document_id}::{adj_chunk.chunk_id}"
                    if key not in seen_keys:
                        expanded.append(
                            RetrievalResult(
                                chunk_id=adj_chunk.chunk_id,
                                document_id=adj_chunk.document_id,
                                text=adj_chunk.text,
                                score=result.score * 0.5,  # Lower score for expansions
                                page=adj_chunk.page,
                                section_path=adj_chunk.section_path,
                                method="expansion",
                                chunk_type=adj_chunk.chunk_type,
                                metadata=adj_chunk.metadata,
                            )
                        )
                        seen_keys.add(key)
                        expansions_added += 1
                        if expansions_added >= expansion_budget:
                            break

            # Sibling expansion: find chunks with same section path
            if result.section_path and expansions_added < expansion_budget:
                siblings = self._find_sibling_chunks(
                    result.document_id, result.section_path, result.chunk_id
                )
                for sibling in siblings[:2]:
                    sib_doc_id = str(sibling.get("document_id", sibling.get("doc_id", "")))
                    sib_chunk_id = str(sibling.get("chunk_id", ""))
                    key = f"{sib_doc_id}::{sib_chunk_id}"
                    if key not in seen_keys:
                        expanded.append(
                            RetrievalResult(
                                chunk_id=sib_chunk_id,
                                document_id=sib_doc_id,
                                text=sibling.get("text", ""),
                                score=result.score * 0.4,
                                page=sibling.get("page"),
                                section_path=sibling.get("section_path", []),
                                method="expansion",
                                chunk_type=sibling.get("chunk_type", "paragraph"),
                                metadata=sibling.get("metadata", {}),
                            )
                        )
                        seen_keys.add(key)
                        expansions_added += 1
                        if expansions_added >= expansion_budget:
                            break

        return expanded

    def _find_sibling_chunks(
        self, document_id: str, section_path: list[str], exclude_chunk_id: str
    ) -> list[Any]:
        """Find chunks sharing the same parent section."""
        if not section_path:
            return []

        # Match on parent section (all but last element)
        parent_section = section_path[:-1] if len(section_path) > 1 else section_path
        siblings = []

        doc_chunks = self._chunks_by_doc.get(document_id, [])
        for chunk in doc_chunks:
            if str(chunk.get("chunk_id", "")) == exclude_chunk_id:
                continue
            chunk_section = chunk.get("section_path", [])
            if not chunk_section:
                continue
            chunk_parent = chunk_section[:-1] if len(chunk_section) > 1 else chunk_section
            if chunk_parent == parent_section:
                siblings.append(chunk)

        return siblings[:4]

    def _dedup_and_budget(
        self,
        results: list[RetrievalResult],
        max_results: int,
    ) -> list[RetrievalResult]:
        """Deduplicate results and enforce character budget.

        Deduplication:
        - Exact text duplicates removed
        - High-overlap chunks (same doc, adjacent) merged

        Budget:
        - Enforce max_results count
        - Enforce max_total_chars
        """
        # Deduplicate by (document_id, chunk_id)
        seen_keys: set[str] = set()
        deduped: list[RetrievalResult] = []
        seen_texts: set[str] = set()

        for result in results:
            key = f"{result.document_id}::{result.chunk_id}"
            if key in seen_keys:
                continue

            # Text dedup (normalized)
            text_norm = re.sub(r"\s+", "", result.text[:200])
            if text_norm in seen_texts:
                continue

            seen_keys.add(key)
            seen_texts.add(text_norm)
            deduped.append(result)

        # Sort by score (should already be sorted, but ensure after dedup)
        deduped.sort(key=lambda r: -r.score)

        # Enforce count budget
        deduped = deduped[:max_results]

        # Enforce character budget
        total_chars = 0
        budgeted: list[RetrievalResult] = []
        for result in deduped:
            text_len = len(result.text)
            if total_chars + text_len > self.config.max_total_chars:
                # Truncate this result to fit
                remaining = self.config.max_total_chars - total_chars
                if remaining > 100:  # Only include if meaningful content remains
                    result.text = result.text[:remaining]
                    budgeted.append(result)
                break
            budgeted.append(result)
            total_chars += text_len

        return budgeted

    # --- Convenience Methods ---

    def retrieve_for_documents(
        self,
        query: str,
        document_ids: list[str],
        limit: int = 10,
    ) -> list[RetrievalResult]:
        """Retrieve chunks from specific documents (skips Stage 1)."""
        return self.retrieve(query, document_ids=document_ids, limit=limit)

    def get_document_profile(self, document_id: str) -> DocumentProfile | None:
        """Get the profile for a specific document."""
        return self.catalog.profiles.get(document_id)

    def list_documents(self) -> list[str]:
        """List all loaded document IDs."""
        return list(self.catalog.profiles.keys())
