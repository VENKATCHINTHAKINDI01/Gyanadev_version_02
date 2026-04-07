"""
rag/pipeline.py — End-to-end RAG pipeline for GyanaDev Guru.
"""
from __future__ import annotations
import logging
import time
from dataclasses import dataclass, field

from api.config import Settings
from db.mongo_store import AsyncMongoStore
from db.qdrant_store import QdrantStore
from groq_client.client import GroqClient
from guru.teacher import Guru
from memory.pronunciation_tracker import PronunciationCoach
from memory.session_manager import SessionManager
from multilingual.sarvam import LanguageDetector
from rag.guardrails import Guardrails
from rag.retriever import HybridRetriever

logger = logging.getLogger(__name__)


@dataclass
class GyanadevaResponse:
    answer: str
    sources: list[str]
    language: str
    is_grounded: bool
    faithfulness: float
    is_out_of_scope: bool
    pronunciation_correction: str | None
    latency_ms: dict[str, float] = field(default_factory=dict)


class GyanadevaRAGPipeline:

    def __init__(self, settings: Settings):
        self.settings = settings
        self._llm: GroqClient | None = None
        self._qdrant: QdrantStore | None = None
        self._mongo: AsyncMongoStore | None = None
        self._retriever: HybridRetriever | None = None
        self._guru: Guru | None = None
        self._guardrails: Guardrails | None = None
        self._session_mgr: SessionManager | None = None
        self._coach: PronunciationCoach | None = None
        self._detector: LanguageDetector | None = None

    # ── LLM ────────────────────────────────────────────

    @property
    def llm(self) -> GroqClient:
        if not self._llm:
            model = self.settings.sarvam_llm_model

            # ✅ Safety fallback
            if model not in {"sarvam-m", "sarvam-30b", "sarvam-105b"}:
                logger.warning(f"Invalid model '{model}', falling back to 'sarvam-m'")
                model = "sarvam-m"

            self._llm = GroqClient(
                api_key=self.settings.sarvam_api_key,
                llm_model=model,
                embed_model="all-MiniLM-L6-v2",
                temperature=self.settings.groq_temperature,
                max_tokens=self.settings.groq_max_tokens,
            )
        return self._llm

    # ── Stores ─────────────────────────────────────────

    @property
    def qdrant(self) -> QdrantStore:
        if not self._qdrant:
            self._qdrant = QdrantStore(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
                collection_name=self.settings.qdrant_collection,
            )
        return self._qdrant

    @property
    def mongo(self) -> AsyncMongoStore:
        if not self._mongo:
            self._mongo = AsyncMongoStore(
                uri=self.settings.mongodb_uri,
                db_name=self.settings.mongodb_db,
            )
        return self._mongo

    # ── Retriever ──────────────────────────────────────

    @property
    def retriever(self) -> HybridRetriever:
        if not self._retriever:
            self._retriever = HybridRetriever(
                qdrant=self.qdrant,
                groq=self.llm,  # ✅ keep param name same (avoid breaking retriever)
                alpha=self.settings.hybrid_alpha,
                top_k=self.settings.top_k_retrieval,
            )
        return self._retriever

    # ── Guru ───────────────────────────────────────────

    @property
    def guru(self) -> Guru:
        if not self._guru:
            self._guru = Guru(groq_client=self.llm)  # ✅ keep param name same
        return self._guru

    # ── Guardrails ─────────────────────────────────────

    @property
    def guardrails(self) -> Guardrails:
        if not self._guardrails:
            self._guardrails = Guardrails(
                min_faithfulness=self.settings.min_faithfulness_score
            )
        return self._guardrails

    # ── Memory ─────────────────────────────────────────

    @property
    def session_mgr(self) -> SessionManager:
        if not self._session_mgr:
            self._session_mgr = SessionManager(mongo=self.mongo)
        return self._session_mgr

    @property
    def coach(self) -> PronunciationCoach:
        if not self._coach:
            self._coach = PronunciationCoach(mongo=self.mongo)
        return self._coach

    # ── Language ───────────────────────────────────────

    @property
    def detector(self) -> LanguageDetector:
        if not self._detector:
            self._detector = LanguageDetector()
        return self._detector

    # ── Main ───────────────────────────────────────────

    async def answer(
        self,
        student_id: str,
        question: str,
        language: str = "auto",
        book_filter: str | None = None,
    ) -> GyanadevaResponse:

        timings: dict[str, float] = {}
        t_total = time.perf_counter()

        # 1. Language detection
        if language == "auto":
            language = self.detector.detect(question)

        # 3. Scope check
        if not self.guardrails.is_in_scope(question):
            return GyanadevaResponse(
                answer=self.guardrails.out_of_scope_message(language),
                sources=[],
                language=language,
                is_grounded=False,
                faithfulness=1.0,
                is_out_of_scope=True,
                pronunciation_correction=None,
            )

        # 4. Context
        t0 = time.perf_counter()
        context = await self.session_mgr.get_session_context(student_id)
        student = context.get("student", {})
        history = context.get("history", [])
        teaching_level = context.get("teaching_level", 2)
        timings["context_ms"] = (time.perf_counter() - t0) * 1000

        # 5. Pronunciation
        t0 = time.perf_counter()
        pronunciation_note = await self.coach.log_and_build_correction(
            student_id=student_id,
            transcript=question,
            student_name=student.get("name", "Student"),
        )
        timings["pronunciation_ms"] = (time.perf_counter() - t0) * 1000

        # 6. Retrieval
        t0 = time.perf_counter()
        candidates = self.retriever.retrieve(
            query=question,
            top_k=self.settings.top_k_retrieval,
            book_filter=book_filter,
        )

        top_chunks = sorted(
            candidates, key=lambda c: c.hybrid_score, reverse=True
        )[: self.settings.top_k_rerank]

        timings["retrieval_ms"] = (time.perf_counter() - t0) * 1000

        # 7. Prompt
        context_text = self.guru.format_context(top_chunks)

        system_prompt = self.guru.build_system_prompt(
            student=student,
            context_passages=context_text,
            teaching_level=teaching_level,
            pronunciation_note=pronunciation_note or "",
            response_language=language,
        )

        # 8. Generate
        t0 = time.perf_counter()
        history_messages = self.session_mgr.history_to_messages(history)

        answer_text = self.guru.generate(
            system_prompt=system_prompt,
            history=history_messages,
            user_question=question,
        )

        timings["generation_ms"] = (time.perf_counter() - t0) * 1000

        # 9. Faithfulness
        guardrail = self.guardrails.check_faithfulness(
            query=question,
            answer=answer_text,
            context_chunks=[c.text for c in top_chunks],
        )

        if not guardrail.is_safe and guardrail.safe_fallback:
            answer_text = guardrail.safe_fallback

        # 10. Save
        top_book = top_chunks[0].book if top_chunks else None

        await self.session_mgr.save_turn(
            student_id=student_id,
            user_message=question,
            assistant_response=answer_text,
            book=top_book,
            topic=question[:60],
            sources=[c.source_citation for c in top_chunks],
            language=language,
        )

        timings["total_ms"] = (time.perf_counter() - t_total) * 1000

        return GyanadevaResponse(
            answer=answer_text,
            sources=[c.source_citation for c in top_chunks],
            language=language,
            is_grounded=guardrail.is_safe,
            faithfulness=guardrail.faithfulness_score,
            is_out_of_scope=False,
            pronunciation_correction=pronunciation_note,
            latency_ms=timings,
        )