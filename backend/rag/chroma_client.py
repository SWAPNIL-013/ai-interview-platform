"""
rag/chroma_client.py — Initializes ChromaDB with persistent storage.

All RAG modules obtain their collection through get_collection().
This ensures a single client instance and avoids duplicate DB handles.
"""

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from functools import lru_cache
from loguru import logger

from backend.config import get_settings
from backend.utils.llm_factory import get_embeddings   # provider-agnostic

settings = get_settings()

# ── Collection name constants (avoid magic strings) ──────────────────────────
COLLECTION_RESUME       = "resume_chunks"
COLLECTION_ASSESSMENT   = "dsa_questions"
COLLECTION_MEMORY       = "candidate_memory"
COLLECTION_ROADMAP      = "roadmap_topics"


@lru_cache()
def get_chroma_client() -> chromadb.PersistentClient:
    """Singleton persistent ChromaDB client."""
    logger.info(f"Initialising ChromaDB at: {settings.chroma_persist_dir}")
    return chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_vectorstore(collection_name: str) -> Chroma:
    """
    Returns a LangChain Chroma vectorstore for the given collection.
    Embedding provider is controlled by EMBEDDING_PROVIDER in .env.
    """
    return Chroma(
        client=get_chroma_client(),
        collection_name=collection_name,
        embedding_function=get_embeddings(),
    )
