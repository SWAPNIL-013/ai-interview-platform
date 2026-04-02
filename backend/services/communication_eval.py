"""
services/communication_eval.py — English Communication Evaluation.

Supports TWO modes:
  1. Voice mode  — audio file → Whisper transcription → LLM evaluation
  2. Text mode   — direct text → LLM evaluation

No RAG. Pure LLM scoring on 5 dimensions.
"""

import json
import io
from typing import Dict, Any
from loguru import logger
from langchain_core.messages import HumanMessage, SystemMessage

from backend.config import get_settings

settings = get_settings()


def _get_llm(temperature: float = 0.2):
    from backend.utils.llm_factory import get_llm
    return get_llm(temperature=temperature)


def transcribe_audio(audio_bytes: bytes, filename: str = "audio.webm") -> str:
    """Transcribe audio using OpenAI Whisper API. Returns transcript text."""
    import openai
    client = openai.OpenAI(api_key=settings.openai_api_key)
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = filename
    logger.info(f"Transcribing audio ({len(audio_bytes)} bytes)")
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file,
        response_format="text",
    )
    logger.info(f"Transcription complete: {len(transcript)} chars")
    return transcript


def evaluate_communication(text: str, context: str = "technical interview answer") -> Dict[str, Any]:
    """
    Evaluate English communication quality.
    Works identically for voice-transcribed and typed text.
    """
    if not text or len(text.strip()) < 10:
        return {"error": "Response too short to evaluate.", "overall_score": 0}

    llm = _get_llm()
    user_prompt = f"""CONTEXT: {context}

CANDIDATE RESPONSE:
\"\"\"{text}\"\"\"

Evaluate and return this exact JSON:
{{
  "grammar_score": <0-10>,
  "clarity_score": <0-10>,
  "confidence_score": <0-10>,
  "technical_articulation_score": <0-10>,
  "conciseness_score": <0-10>,
  "overall_score": <0-10 weighted average>,
  "word_count": <integer>,
  "grammar_issues": ["issue1"],
  "filler_words_detected": ["um", "uh"],
  "clarity_feedback": "...",
  "confidence_feedback": "...",
  "strengths": ["strength1", "strength2"],
  "improvements": ["improvement1"],
  "corrected_example": "Rewritten version showing ideal phrasing...",
  "overall_feedback": "2-3 sentence holistic assessment"
}}"""

    response = llm.invoke([
        SystemMessage(content=(
            "You are an expert English language coach for technical interviews. "
            "Evaluate strictly and constructively. Respond ONLY in valid JSON."
        )),
        HumanMessage(content=user_prompt),
    ])

    raw = response.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        result = {"overall_score": 5.0, "overall_feedback": response.content, "raw": True}

    result["evaluation_context"]  = context
    result["text_length_words"]   = len(text.split())
    return result


def evaluate_behavioral_answer(question: str, answer: str) -> Dict[str, Any]:
    """Evaluate a STAR-method behavioral answer."""
    llm = _get_llm()
    response = llm.invoke([
        SystemMessage(content=(
            "You are a senior HR interviewer. Evaluate STAR method structure and "
            "communication quality. Respond ONLY in JSON."
        )),
        HumanMessage(content=(
            f"QUESTION: {question}\n\nANSWER: {answer}\n\n"
            'Return: {"star_situation":<0-10>,"star_task":<0-10>,"star_action":<0-10>,'
            '"star_result":<0-10>,"communication_score":<0-10>,"overall_score":<0-10>,'
            '"missing_components":[],"feedback":"...","example_improvement":"..."}'
        )),
    ])
    raw = response.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"raw_feedback": response.content, "overall_score": 5.0}


def generate_interview_question(topic: str = "general", difficulty: str = "medium") -> str:
    """Generate a spoken interview question for voice interview mode."""
    llm = _get_llm()
    response = llm.invoke([
        SystemMessage(content="You are a technical interviewer. Generate ONE clear interview question. Just the question, nothing else."),
        HumanMessage(content=f"Generate a {difficulty} {topic} interview question suitable for a verbal answer."),
    ])
    return response.content.strip()
