"""
utils/llm_factory.py — Provider-agnostic LLM and embedding factory.

USAGE:
    from backend.utils.llm_factory import get_llm, get_embeddings, transcribe_audio

    llm = get_llm()                      # uses LLM_PROVIDER from .env
    llm = get_llm(temperature=0.7)       # override temperature
    llm = get_llm(provider="openai")     # force provider for this call

TIMEOUTS:
    Ollama on CPU can take 90-180s for long answers.
    OLLAMA_TIMEOUT in .env controls this (default 180s).
    Prompts are trimmed to OLLAMA_MAX_TOKENS chars to prevent overruns.

PROVIDERS:
    - openai: GPT-4, GPT-4o, GPT-3.5-Turbo
    - ollama: Local Llama, Mistral, etc.
    - gemini: Google Gemini (2.0 Flash, Pro, etc.)
"""

from typing import Literal, Optional, Union
from functools import lru_cache
from loguru import logger

from backend.config import get_settings

settings = get_settings()

LLMType = Union["ChatOpenAI", "ChatOllama", "ChatGoogleGenerativeAI"]  # type: ignore


def get_llm(
    temperature: float = 0.2,
    provider: Optional[Literal["openai", "ollama", "gemini"]] = None,
    model: Optional[str] = None,
) -> LLMType:
    """Returns ChatOllama, ChatOpenAI, or ChatGoogleGenerativeAI based on LLM_PROVIDER in .env."""
    active_provider = (provider or settings.llm_provider).lower()
    if active_provider == "ollama":
        return _get_ollama_llm(temperature=temperature, model=model)
    elif active_provider == "openai":
        return _get_openai_llm(temperature=temperature, model=model)
    elif active_provider == "gemini":
        return _get_gemini_llm(temperature=temperature, model=model)
    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: '{active_provider}'. "
            "Set LLM_PROVIDER=ollama, ollama, or gemini in .env"
        )


def _get_ollama_llm(temperature: float = 0.2, model: Optional[str] = None):
    """Build ChatOllama with explicit timeout to prevent hanging requests."""
    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        raise ImportError("Run: pip install langchain-ollama")

    model_name = model or settings.ollama_llm_model
    timeout    = settings.ollama_timeout

    logger.debug(f"LLM → Ollama | model={model_name} | temp={temperature} | timeout={timeout}s")

    return ChatOllama(
        model=model_name,
        base_url=settings.ollama_base_url,
        temperature=temperature,
        timeout=timeout,            # seconds — prevents infinite hang on slow CPU
        num_predict=1024,           # max tokens to generate — keeps responses fast
    )


def _get_openai_llm(temperature: float = 0.2, model: Optional[str] = None):
    """Build ChatOpenAI instance."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise ImportError("Run: pip install langchain-openai")

    model_name = model or settings.openai_llm_model
    logger.debug(f"LLM → OpenAI | model={model_name} | temp={temperature}")

    return ChatOpenAI(
        model=model_name,
        openai_api_key=settings.openai_api_key,
        temperature=temperature,
        timeout=60,
        max_retries=2,
    )


def _get_gemini_llm(temperature: float = 0.2, model: Optional[str] = None):
    """Build ChatGoogleGenerativeAI instance for Google Gemini."""
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError:
        raise ImportError("Run: pip install langchain-google-genai")

    model_name = model or settings.google_llm_model
    logger.debug(f"LLM → Google Gemini | model={model_name} | temp={temperature}")

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=settings.google_api_key,
        temperature=temperature,
        timeout=60,
    )


# ── Prompt trimmer ─────────────────────────────────────────────────────────────

def trim_for_ollama(text: str, max_chars: int = None) -> str:
    """
    Trim text to max_chars when using Ollama to prevent token overruns.
    Uses OLLAMA_MAX_PROMPT_CHARS from .env (default 3000).
    """
    limit = max_chars or settings.ollama_max_prompt_chars
    if len(text) <= limit:
        return text
    trimmed = text[:limit]
    logger.debug(f"Prompt trimmed {len(text)} → {limit} chars for Ollama")
    return trimmed + "\n[...truncated for model context limit]"


# ── Embeddings factory ─────────────────────────────────────────────────────────

@lru_cache()
def get_embeddings(provider: Optional[str] = None):
    """
    Returns embedding model. Provider from EMBEDDING_PROVIDER in .env.
    huggingface (default, free) | ollama | openai
    """
    active = (provider or settings.embedding_provider).lower()
    if active == "huggingface":
        return _get_hf_embeddings()
    elif active == "ollama":
        return _get_ollama_embeddings()
    elif active == "openai":
        return _get_openai_embeddings()
    else:
        logger.warning(f"Unknown EMBEDDING_PROVIDER '{active}' — using HuggingFace")
        return _get_hf_embeddings()


def _get_hf_embeddings():
    from langchain_community.embeddings import HuggingFaceEmbeddings
    logger.info(f"Embeddings → HuggingFace | model={settings.embedding_model}")
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _get_ollama_embeddings():
    try:
        from langchain_ollama import OllamaEmbeddings
    except ImportError:
        raise ImportError("Run: pip install langchain-ollama")
    logger.info(f"Embeddings → Ollama | model={settings.ollama_embed_model}")
    return OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )


def _get_openai_embeddings():
    from langchain_openai import OpenAIEmbeddings
    logger.info("Embeddings → OpenAI | model=text-embedding-ada-002")
    return OpenAIEmbeddings(
        model="text-embedding-ada-002",
        openai_api_key=settings.openai_api_key,
    )


# ── Whisper transcription ──────────────────────────────────────────────────────

def transcribe_audio(audio_bytes: bytes, filename: str = "audio.webm") -> str:
    """
    Transcribe audio. WHISPER_PROVIDER in .env:
      openai → OpenAI Whisper API (~$0.006/min)
      local  → faster-whisper on CPU (free, pip install faster-whisper)
    """
    if settings.whisper_provider == "local":
        return _transcribe_local(audio_bytes, filename)
    return _transcribe_openai(audio_bytes, filename)


def _transcribe_openai(audio_bytes: bytes, filename: str) -> str:
    import io, openai
    client     = openai.OpenAI(api_key=settings.openai_api_key)
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = filename
    logger.info(f"Whisper → OpenAI | {len(audio_bytes)} bytes")
    return client.audio.transcriptions.create(
        model="whisper-1", file=audio_file, response_format="text"
    )


def _transcribe_local(audio_bytes: bytes, filename: str) -> str:
    try:
        import tempfile, os
        from faster_whisper import WhisperModel
        suffix = ("." + filename.rsplit(".", 1)[-1]) if "." in filename else ".webm"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        logger.info(f"Whisper → local | {len(audio_bytes)} bytes")
        model    = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(tmp_path, beam_size=5)
        transcript  = " ".join(s.text.strip() for s in segments)
        os.unlink(tmp_path)
        return transcript
    except ImportError:
        raise ImportError(
            "faster-whisper not installed.\n"
            "Run: pip install faster-whisper\n"
            "Or set WHISPER_PROVIDER=openai in .env"
        )
