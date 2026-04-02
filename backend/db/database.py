"""
db/database.py — SQLAlchemy engine, session factory, and base model.
All ORM models inherit from `Base`.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from typing import Generator
from backend.config import get_settings

settings = get_settings()

# ── Engine ────────────────────────────────────────────────────────────────────
# connect_args only needed for SQLite (thread-safety)
connect_args = (
    {"check_same_thread": False}
    if settings.database_url.startswith("sqlite")
    else {}
)

engine = create_engine(
    settings.database_url,
    connect_args=connect_args,
    echo=settings.debug,       # SQL logging in debug mode
)

# ── Session factory ───────────────────────────────────────────────────────────
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# ── Declarative base for all ORM models ──────────────────────────────────────
Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency: yields a DB session per request,
    guarantees session.close() even on exceptions.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all tables on startup (dev convenience)."""
    # Import models so SQLAlchemy registers them before create_all
    from backend.models import candidate, assessment, roadmap, score_tracking  # noqa: F401
    Base.metadata.create_all(bind=engine)
