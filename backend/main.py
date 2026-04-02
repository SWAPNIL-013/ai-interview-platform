"""
main.py — FastAPI application entry point.

Registers all routers, initialises DB tables and ChromaDB on startup.
Run with: uvicorn backend.main:app --reload
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from backend.config import get_settings
from backend.db.database import init_db

settings = get_settings()


# ── Startup / Shutdown ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run setup tasks on startup, cleanup on shutdown."""
    logger.info("🚀 Starting AI Interview Platform backend...")

    # 1. Create SQLite tables
    init_db()
    logger.info("✅ Database tables ready")

    # 2. Index DSA questions into ChromaDB (idempotent)
    try:
        from backend.rag.assessment_rag import index_dsa_questions
        count = index_dsa_questions()
        logger.info(f"✅ DSA questions indexed: {count} entries")
    except Exception as e:
        logger.warning(f"⚠️  DSA indexing skipped: {e}")

    # 3. Index roadmap topics into ChromaDB (idempotent)
    try:
        from backend.rag.roadmap_rag import index_roadmap_topics
        count = index_roadmap_topics()
        logger.info(f"✅ Roadmap topics indexed: {count} entries")
    except Exception as e:
        logger.warning(f"⚠️  Roadmap indexing skipped: {e}")

    logger.info("🎯 Backend ready — visit http://localhost:8000/docs")
    yield

    logger.info("Shutting down...")


# ── App Factory ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Interview Preparation Platform",
    description=(
        "Modular AI-powered interview prep system with:\n"
        "- Resume Screening (Lightweight RAG)\n"
        "- Technical Assessment Engine (Full RAG)\n"
        "- Candidate Memory & Insight Engine (Strong RAG)\n"
        "- Adaptive Difficulty System\n"
        "- Roadmap-Based Learning\n"
        "- English Communication Evaluation"
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS (allow Streamlit frontend) ───────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register Routers ──────────────────────────────────────────────────────────
from backend.routers.resume_router        import router as resume_router
from backend.routers.assessment_router    import router as assessment_router
from backend.routers.candidate_router     import router as candidate_router
from backend.routers.roadmap_router       import router as roadmap_router
from backend.routers.communication_router import router as comm_router
from backend.routers.analytics_router     import router as analytics_router

app.include_router(resume_router)
app.include_router(assessment_router)
app.include_router(candidate_router)
app.include_router(roadmap_router)
app.include_router(comm_router)
app.include_router(analytics_router)


# ── Health Check ──────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {
        "status":  "running",
        "version": "1.0.0",
        "docs":    "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "healthy", "model": settings.active_llm_model}


@app.get("/provider-status", tags=["Health"])
async def provider_status():
    """Shows the active LLM/embedding/whisper providers at a glance."""
    return {
        "llm_provider":       settings.llm_provider,
        "active_llm_model":   settings.active_llm_model,
        "ollama_url":         settings.ollama_base_url if settings.is_ollama else None,
        "embedding_provider": settings.embedding_provider,
        "whisper_provider":   settings.whisper_provider,
        "openai_key_set":     settings.openai_api_key != "sk-placeholder",
    }


# ── Dev runner ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=settings.debug,
    )
