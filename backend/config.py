"""
config.py — Central configuration loaded from .env
All modules import settings from here; never hardcode secrets.

Provider selection:
  LLM_PROVIDER=openai   → uses OpenAI API (GPT models)
  LLM_PROVIDER=ollama   → uses local Ollama server (Llama, Mistral, etc.)

Switch providers by changing LLM_PROVIDER in .env — no code changes needed.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ── Provider switch ────────────────────────────────────
    # "openai" or "ollama" or "gemini"
    llm_provider: str = "ollama"

    # ── OpenAI settings ────────────────────────────────────
    openai_api_key: str = "sk-placeholder"
    openai_llm_model: str = "gpt-4o-mini"

    # ── Google Gemini settings ─────────────────────────────
    google_api_key: str = "placeholder"
    google_llm_model: str = "gemini-2.0-flash"

    # ── Ollama settings ────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "llama3.2"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_timeout: int = 180            # seconds — increase if your CPU is slow
    ollama_max_prompt_chars: int = 3000  # trim long prompts to avoid OOM on small models

    # ── Whisper (always OpenAI — no local alternative needed) ──
    # Set whisper_provider=local to use faster-whisper offline
    whisper_provider: str = "openai"          # "openai" | "local"

    # ── Embeddings ─────────────────────────────────────────
    # "auto"         → picks based on llm_provider (ollama→nomic, openai→ada-002)
    # "huggingface"  → always use local sentence-transformers (free, always works)
    # "openai"       → always use OpenAI ada-002
    embedding_provider: str = "huggingface"
    embedding_model: str = "all-MiniLM-L6-v2"   # used when embedding_provider=huggingface

    # ── ChromaDB ───────────────────────────────────────────
    chroma_persist_dir: str = "./chroma_db"

    # ── Database ───────────────────────────────────────────
    database_url: str = "sqlite:///./interview_platform.db"

    # ── App ────────────────────────────────────────────────
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    debug: bool = True

    # ── Convenience properties ─────────────────────────────
    @property
    def active_llm_model(self) -> str:
        """Returns the model name for the active provider."""
        if self.llm_provider == "ollama":
            return self.ollama_llm_model
        elif self.llm_provider == "openai":
            return self.openai_llm_model
        elif self.llm_provider == "gemini":
            return self.google_llm_model
        return self.ollama_llm_model

    @property
    def is_ollama(self) -> bool:
        return self.llm_provider.lower() == "ollama"

    @property
    def is_openai(self) -> bool:
        return self.llm_provider.lower() == "openai"

    @property
    def is_gemini(self) -> bool:
        return self.llm_provider.lower() == "gemini"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance — read once, reuse everywhere."""
    return Settings()
