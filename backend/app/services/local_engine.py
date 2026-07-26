"""Local search engine - loads real structural chunks and provides BM25 search.

This is the REAL retrieval engine that works entirely locally without any external API.
It loads the 144K structural chunks from the competition data and provides
keyword-based search with domain-aware ranking.
"""

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import jieba

# Data path - configurable via env var for Docker deployment
DATA_ROOT = Path(os.environ.get("STRUCTURAL_DATA_PATH", "D:/Desktop/天池/data/structural"))


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    domain: str
    source: str
    page: int
    chunk_type: str
    section_path: str
    text: str
    tokens: list = field(default_factory=list)


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    domain: str
    source: str
    page: int
    section_path: str
    text: str
    score: float
    method: str = "bm25"


class LocalSearchEngine:
    """BM25 search over 144K real structural chunks."""

    def __init__(self):
        self.chunks: list[ChunkRecord] = []
        self.doc_index: dict[str, list[int]] = {}  # doc_id -> chunk indices
        self.domain_index: dict[str, list[int]] = {}  # domain -> chunk indices
        # BM25 params
        self.k1 = 1.5
        self.b = 0.75
        self.avg_dl = 0.0
        self.doc_freqs: dict[str, int] = {}  # term -> num docs containing it
        self.N = 0
        self._loaded = False
        self._load_time = 0.0

    def load(self, max_chunks: int = 0):
        """Load all structural chunks into memory."""
        if self._loaded:
            return
        t0 = time.time()
        if not DATA_ROOT.exists():
            self._loaded = True
            return

        for domain_dir in sorted(DATA_ROOT.iterdir()):
            if not domain_dir.is_dir():
                continue
            domain = domain_dir.name
            self.domain_index[domain] = []
            for jsonl_file in sorted(domain_dir.glob("*.jsonl")):
                with open(jsonl_file, "r", encoding="utf-8") as f:
                    for line in f:
                        if max_chunks and len(self.chunks) >= max_chunks:
                            break
                        try:
                            d = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        text = d.get("text", "").strip()
                        if not text or len(text) < 10:
                            continue
                        tokens = list(jieba.cut(text))
                        tokens = [t.strip() for t in tokens if t.strip() and len(t.strip()) > 0]
                        rec = ChunkRecord(
                            chunk_id=d.get("chunk_id", f"c{len(self.chunks)}"),
                            doc_id=d.get("doc_id", ""),
                            domain=domain,
                            source=d.get("source", jsonl_file.stem),
                            page=d.get("page", 0),
                            chunk_type=d.get("chunk_type", "text"),
                            section_path=d.get("section_path", ""),
                            text=text,
                            tokens=tokens,
                        )
                        idx = len(self.chunks)
                        self.chunks.append(rec)
                        self.domain_index[domain].append(idx)
                        if rec.doc_id not in self.doc_index:
                            self.doc_index[rec.doc_id] = []
                        self.doc_index[rec.doc_id].append(idx)
                if max_chunks and len(self.chunks) >= max_chunks:
                    break
            if max_chunks and len(self.chunks) >= max_chunks:
                break

        # Build BM25 index
        self.N = len(self.chunks)
        total_len = 0
        for rec in self.chunks:
            total_len += len(rec.tokens)
            seen = set(rec.tokens)
            for t in seen:
                self.doc_freqs[t] = self.doc_freqs.get(t, 0) + 1
        self.avg_dl = total_len / max(self.N, 1)
        self._loaded = True
        self._load_time = time.time() - t0

    @property
    def stats(self) -> dict:
        return {
            "total_chunks": self.N,
            "total_documents": len(self.doc_index),
            "domains": {d: len(idxs) for d, idxs in self.domain_index.items()},
            "load_time_sec": round(self._load_time, 2),
            "loaded": self._loaded,
        }

    def search(
        self,
        query: str,
        top_k: int = 10,
        domain_filter: str | None = None,
        doc_id_filter: list[str] | None = None,
    ) -> list[SearchResult]:
        """BM25 search with optional domain/document filtering."""
        if not self._loaded:
            self.load()
        if self.N == 0:
            return []

        query_tokens = [t.strip() for t in jieba.cut(query) if t.strip()]
        if not query_tokens:
            return []

        # Determine candidate set
        if doc_id_filter:
            candidates = []
            for did in doc_id_filter:
                candidates.extend(self.doc_index.get(did, []))
        elif domain_filter:
            candidates = self.domain_index.get(domain_filter, [])
        else:
            candidates = range(self.N)

        # Score candidates
        scores: list[tuple[float, int]] = []
        for idx in candidates:
            rec = self.chunks[idx]
            score = self._bm25_score(query_tokens, rec)
            if score > 0:
                # Domain bonus for financial queries
                score = self._apply_domain_boost(score, query, rec)
                scores.append((score, idx))

        scores.sort(key=lambda x: -x[0])
        results = []
        for score, idx in scores[:top_k]:
            rec = self.chunks[idx]
            results.append(SearchResult(
                chunk_id=rec.chunk_id,
                doc_id=rec.doc_id,
                domain=rec.domain,
                source=rec.source,
                page=rec.page,
                section_path=rec.section_path,
                text=rec.text,
                score=round(score, 4),
            ))
        return results

    def _bm25_score(self, query_tokens: list[str], rec: ChunkRecord) -> float:
        dl = len(rec.tokens)
        if dl == 0:
            return 0.0
        tf_map: dict[str, int] = {}
        for t in rec.tokens:
            tf_map[t] = tf_map.get(t, 0) + 1

        score = 0.0
        for qt in query_tokens:
            if qt not in tf_map:
                continue
            tf = tf_map[qt]
            df = self.doc_freqs.get(qt, 0)
            idf = max(0.0, __import__("math").log((self.N - df + 0.5) / (df + 0.5) + 1.0))
            tf_norm = (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avg_dl))
            score += idf * tf_norm
        return score

    def _apply_domain_boost(self, score: float, query: str, rec: ChunkRecord) -> float:
        """Boost score based on domain relevance to query."""
        # Regulation queries boost regulatory domain
        if any(kw in query for kw in ["法规", "监管", "规定", "办法", "条例", "准则"]):
            if rec.domain == "regulatory":
                score *= 1.5
        # Financial report queries
        if any(kw in query for kw in ["营收", "利润", "资产", "负债", "现金流", "年报", "财务"]):
            if rec.domain == "financial_reports":
                score *= 1.3
        # Insurance queries
        if any(kw in query for kw in ["保险", "条款", "理赔", "保费", "承保"]):
            if rec.domain == "insurance":
                score *= 1.5
        # Contract queries
        if any(kw in query for kw in ["合同", "协议", "违约", "担保", "抵押"]):
            if rec.domain == "financial_contracts":
                score *= 1.4
        # Research queries
        if any(kw in query for kw in ["研报", "评级", "目标价", "行业", "趋势"]):
            if rec.domain == "research":
                score *= 1.4
        return score

    def get_document_list(self) -> list[dict]:
        """Return list of all documents with metadata."""
        docs = []
        for doc_id, indices in self.doc_index.items():
            if not indices:
                continue
            first = self.chunks[indices[0]]
            # Try to extract entity name from first chunk
            entity = ""
            text_head = first.text[:200]
            # Common patterns for company names
            m = re.search(r'([\u4e00-\u9fa5]{2,20}(?:股份|集团|公司|银行|保险))', text_head)
            if m:
                entity = m.group(1)
            docs.append({
                "doc_id": doc_id,
                "domain": first.domain,
                "source": first.source,
                "entity_name": entity,
                "chunk_count": len(indices),
                "pages": max(self.chunks[i].page for i in indices[:100]) + 1,
            })
        return docs

    def answer_question(self, query: str, top_k: int = 8) -> dict:
        """Full local answer pipeline: search + evidence assembly + structured response."""
        results = self.search(query, top_k=top_k)
        if not results:
            return {
                "answer": f"未找到与「{query}」相关的文档证据。请确认工作空间中已上传相关文档。",
                "evidence": [],
                "sources": [],
            }

        # Assemble evidence-based answer
        evidence_blocks = []
        sources = []
        seen_docs = set()
        for r in results:
            evidence_blocks.append({
                "text": r.text[:500],
                "source": r.source,
                "page": r.page,
                "section": r.section_path,
                "domain": r.domain,
                "score": r.score,
            })
            if r.doc_id not in seen_docs:
                seen_docs.add(r.doc_id)
                sources.append({
                    "doc_id": r.doc_id,
                    "source": r.source,
                    "domain": r.domain,
                    "page": r.page,
                })

        # Build answer from evidence
        answer_parts = []
        answer_parts.append(f"根据检索到的 {len(results)} 条相关证据，以下是与「{query}」相关的信息：\n")

        for i, ev in enumerate(evidence_blocks[:5], 1):
            section_info = f"（{ev['section']}）" if ev['section'] else ""
            answer_parts.append(f"**证据{i}** [{ev['source']}，第{ev['page']+1}页]{section_info}\n")
            # Extract key sentences
            text = ev['text']
            # Find sentences related to query keywords
            query_keywords = set(jieba.cut(query))
            sentences = re.split(r'[。；\n]', text)
            relevant = [s.strip() for s in sentences if s.strip() and any(kw in s for kw in query_keywords if len(kw) > 1)]
            if relevant:
                answer_parts.append(" ".join(relevant[:3]) + "\n")
            else:
                answer_parts.append(text[:200] + "...\n")

        answer = "\n".join(answer_parts)
        return {
            "answer": answer,
            "evidence": evidence_blocks,
            "sources": sources,
        }


# Global singleton
_engine: LocalSearchEngine | None = None


def get_engine() -> LocalSearchEngine:
    global _engine
    if _engine is None:
        _engine = LocalSearchEngine()
    return _engine
