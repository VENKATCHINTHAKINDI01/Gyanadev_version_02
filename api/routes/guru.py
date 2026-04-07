"""api/routes/guru.py — Guru endpoints."""
from __future__ import annotations
import logging
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from auth.routes import get_current_student
from rag.pipeline import GyanadevaRAGPipeline
from api.config import get_settings

router = APIRouter(prefix="/api/v1/guru", tags=["guru"])
logger = logging.getLogger(__name__)
_pipeline: GyanadevaRAGPipeline | None = None

def get_pipeline() -> GyanadevaRAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = GyanadevaRAGPipeline(settings=get_settings())
    return _pipeline

class AskRequest(BaseModel):
    question: str
    language: str = "en"
    book_filter: str | None = None

@router.get("/welcome")
async def get_welcome(student=Depends(get_current_student)):
    try:
        name = student.get("name", "Student").split()[0]
        last_topic = student.get("last_topic", "")
        last_book = {
            "mahabharata": "Mahabharata", "ramayana": "Ramayana",
            "bhagavad_gita": "Bhagavad Gita",
        }.get(student.get("last_book", ""), "our sacred texts")
        streak = student.get("streak", 0)
        msg = f"Welcome back, {name}-ji! "
        if streak > 1:
            msg += f"You have been learning for {streak} days — wonderful! "
        if last_topic and last_topic != "the introduction":
            msg += f"Last time we explored {last_topic} from the {last_book}. Shall we continue?"
        else:
            msg += "What would you like to learn today from the Mahabharata, Ramayana, or Bhagavad Gita?"
        return {"message": msg, "student_name": name, "streak": streak}
    except Exception as e:
        return {"message": "Welcome! What would you like to learn today?", "streak": 0}

async def _prepare(request: AskRequest, student: dict):
    """Shared setup for ask and ask/stream."""
    from multilingual.sarvam import LanguageDetector
    pipeline = get_pipeline()
    language = request.language or student.get("preferred_language", "en")
    if language == "auto":
        language = LanguageDetector().detect(request.question, fallback="en")

    from memory.session_manager import SessionManager
    session_mgr = SessionManager(mongo=pipeline.mongo)
    context = await session_mgr.get_session_context(student["student_id"])
    student_doc = context.get("student", student)
    history = context.get("history", [])
    teaching_level = context.get("teaching_level", 2)

    from memory.pronunciation_tracker import PronunciationCoach
    coach = PronunciationCoach(mongo=pipeline.mongo)
    pron_errors = coach.detect_errors(request.question)
    pron_note = coach.build_correction_message(pron_errors, student_doc.get("name", ""))

    # Retrieve from ALL books — no pre-filter
    candidates = pipeline.retriever.retrieve(
        request.question,
        book_filter=request.book_filter,   # None means search all books
        top_k=20,
    )
    top_chunks = candidates[:3]

    context_text = pipeline.guru.format_context(top_chunks)
    system_prompt = pipeline.guru.build_system_prompt(
        student=student_doc,
        context_passages=context_text,
        teaching_level=teaching_level,
        pronunciation_note=pron_note,
        response_language=language,
    )
    history_messages = SessionManager.history_to_messages(history)
    sources = list({c.source_citation for c in top_chunks if c.source_citation})
    return pipeline, session_mgr, student_doc, history_messages, system_prompt, language, sources, top_chunks

@router.post("/ask")
async def ask_guru(request: AskRequest, student=Depends(get_current_student)):
    if not request.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    try:
        pipeline, session_mgr, student_doc, history_messages, system_prompt, language, sources, top_chunks = await _prepare(request, student)
        answer = pipeline.guru.generate(system_prompt, history_messages, request.question, language)
        top_book = top_chunks[0].book if top_chunks else None
        await session_mgr.save_turn(
            student_id=student["student_id"],
            user_message=request.question,
            assistant_response=answer,
            book=top_book,
            topic=request.question[:60],
            sources=[c.source_citation for c in top_chunks],
            language=language,
        )
        return {"answer": answer, "language": language, "sources": sources, "is_grounded": True}
    except Exception as e:
        logger.error(f"Guru ask error: {e}", exc_info=True)
        raise HTTPException(500, str(e))

@router.post("/ask/stream")
async def ask_guru_stream(request: AskRequest, student=Depends(get_current_student)):
    if not request.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    try:
        pipeline, session_mgr, student_doc, history_messages, system_prompt, language, sources, top_chunks = await _prepare(request, student)

        async def event_stream():
            full = ""
            try:
                for chunk in pipeline.guru.stream(system_prompt, history_messages, request.question, language):
                    full += chunk
                    yield f"data: {chunk}\n\n"
                yield "data: [DONE]\n\n"
                top_book = top_chunks[0].book if top_chunks else None
                await session_mgr.save_turn(
                    student_id=student["student_id"],
                    user_message=request.question,
                    assistant_response=full,
                    book=top_book,
                    topic=request.question[:60],
                    sources=[c.source_citation for c in top_chunks],
                    language=language,
                )
            except Exception as e:
                logger.error(f"Stream error: {e}", exc_info=True)
                yield f"data: [ERROR]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream",
                                  headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    except Exception as e:
        logger.error(f"Guru stream setup: {e}", exc_info=True)
        raise HTTPException(500, str(e))
