"""api/main.py — FastAPI application."""
from __future__ import annotations
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from api.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("api.main")

@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    logger.info("🚀 GyanaDev API starting")
    logger.info(f"   LLM  : {s.groq_llm_model}")
    logger.info(f"   Embed: all-MiniLM-L6-v2 (local)")
    logger.info(f"   VDB  : Qdrant ({s.qdrant_collection})")
    logger.info(f"   Mem  : MongoDB ({s.mongodb_db})")
    yield
    logger.info("👋 GyanaDev shutting down")

def create_app() -> FastAPI:
    app = FastAPI(title="GyanaDev API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"],
                       allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    from api.routes.health  import router as health_router
    from api.routes.guru    import router as guru_router
    from api.routes.audio   import router as audio_router
    from api.routes.profile import router as profile_router
    from auth.routes        import router as auth_router

    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(guru_router)
    app.include_router(audio_router)
    app.include_router(profile_router)
    return app

app = create_app()
