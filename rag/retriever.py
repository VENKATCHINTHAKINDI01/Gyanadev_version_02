"""
rag/retriever.py — Hybrid dense + BM25 retriever.

FIX 5: Removed book filter from dense search so ALL books are searched.
        Previously the filter was too strict — only the selected book
        was searched, so Mahabharata/Ramayana chunks were never returned
        when the student hadn't explicitly set a book filter.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from groq_client.client import GroqClient
from db.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id:        str
    text:            str
    book:            str
    section_name:    str
    section_number:  int
    verse_start:     int | None
    verse_end:       int | None
    characters:      list[str]
    topics:          list[str]
    source_citation: str
    inline_ref:      str
    dense_score:     float
    bm25_score:      float
    hybrid_score:    float


class HybridRetriever:
    """
    Two-stage retrieval:
      1. Dense  — Qdrant vector search with optional book filter
      2. Sparse — BM25 over all stored chunks
      3. Merge  — weighted hybrid score
    """

    def __init__(
        self,
        qdrant: QdrantStore,
        groq: GroqClient,
        alpha: float = 0.6,
        top_k: int = 20,
    ):
        self.qdrant = qdrant
        self.groq   = groq
        self.alpha  = alpha
        self.top_k  = top_k
        self._bm25  = None
        self._docs  = []    # raw payloads for BM25

    # ── BM25 index ────────────────────────────────────────────────

    def _build_bm25(self):
        """Build BM25 index from ALL chunks in Qdrant."""
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            logger.warning("rank_bm25 not installed — BM25 disabled")
            return

        logger.info("Building BM25 index from Qdrant…")
        all_docs = self.qdrant.scroll_all()   # returns list of payloads
        if not all_docs:
            logger.warning("Qdrant returned 0 documents — BM25 index empty")
            return

        self._docs = all_docs
        tokenized  = [
            (d.get("clean_text") or d.get("text", "")).lower().split()
            for d in all_docs
        ]
        self._bm25 = BM25Okapi(tokenized)
        logger.info(f"BM25 index built: {len(all_docs)} documents")

    # ── Main retrieval ────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        book_filter: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        k = top_k or self.top_k

        # Embed query
        query_vec = self.groq.embed_query(query)

        # ── Dense retrieval ──────────────────────────────────────
        # IMPORTANT: search ALL books first, then apply book filter after merge.
        # Filtering before retrieval means Mahabharata/Ramayana are skipped
        # when no explicit filter is set but the answer lives in those books.
        dense_results = self.qdrant.search(
            query_vector=query_vec,
            top_k=k * 2,           # retrieve more candidates before filtering
            book_filter=None,      # NO pre-filter — let all books compete
        )

        # If a specific book is selected, boost that book's results
        # instead of hard-filtering (so related passages still surface)
        if book_filter:
            for r in dense_results:
                if r.get("book") == book_filter:
                    r["score"] = r.get("score", 0) * 1.3  # 30% boost

        # ── BM25 retrieval ───────────────────────────────────────
        if self._bm25 is None:
            self._build_bm25()

        bm25_results: list[dict] = []
        if self._bm25 and self._docs:
            tokens = query.lower().split()
            scores = self._bm25.get_scores(tokens)
            top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
            for idx in top_idx:
                doc = self._docs[idx].copy()
                doc["score"]     = float(scores[idx])
                doc["chunk_id"]  = doc.get("chunk_id", str(idx))
                bm25_results.append(doc)

        # ── Merge ────────────────────────────────────────────────
        by_id: dict[str, dict] = {}

        for r in dense_results:
            cid = r.get("chunk_id", "")
            if cid not in by_id:
                by_id[cid] = dict(r, dense_score=r.get("score", 0), bm25_score=0.0)
            else:
                by_id[cid]["dense_score"] = max(by_id[cid]["dense_score"], r.get("score", 0))

        max_bm25 = max((r.get("score", 0) for r in bm25_results), default=1.0) or 1.0
        for r in bm25_results:
            cid        = r.get("chunk_id", "")
            norm_score = r.get("score", 0) / max_bm25
            if cid not in by_id:
                by_id[cid] = dict(r, dense_score=0.0, bm25_score=norm_score)
            else:
                by_id[cid]["bm25_score"] = max(by_id[cid].get("bm25_score", 0), norm_score)

        # ── Score and rank ───────────────────────────────────────
        chunks = []
        for r in by_id.values():
            hybrid = self.alpha * r["dense_score"] + (1 - self.alpha) * r["bm25_score"]
            chunks.append(RetrievedChunk(
                chunk_id=r.get("chunk_id", ""),
                text=r.get("text", ""),
                book=r.get("book", ""),
                section_name=r.get("section_name", ""),
                section_number=int(r.get("section_number", 0)),
                verse_start=r.get("verse_start"),
                verse_end=r.get("verse_end"),
                characters=r.get("characters", []),
                topics=r.get("topics", []),
                source_citation=r.get("source_citation", ""),
                inline_ref=r.get("inline_ref", ""),
                dense_score=r["dense_score"],
                bm25_score=r["bm25_score"],
                hybrid_score=hybrid,
            ))

        chunks.sort(key=lambda c: c.hybrid_score, reverse=True)
        return chunks[:k]