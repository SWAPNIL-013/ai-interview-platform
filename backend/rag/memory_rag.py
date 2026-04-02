"""
rag/memory_rag.py — Candidate Memory & Insight Engine (Strong RAG).

Every answer, score, and feedback is stored in ChromaDB.
RAG is used to:
  - Retrieve past patterns (weak areas, repeated mistakes)
  - Generate weakness analysis
  - Predict interview readiness
"""

import json
import datetime
from typing import Dict, List, Any
from loguru import logger
from langchain_core.messages import HumanMessage, SystemMessage

from backend.rag.chroma_client import get_vectorstore, COLLECTION_MEMORY
from backend.config import get_settings

settings = get_settings()


def _get_llm(temperature: float = 0.4):
    from backend.utils.llm_factory import get_llm
    return get_llm(temperature=temperature)


# ── Store Memory Entry ─────────────────────────────────────────────────────────

def store_candidate_memory(
    candidate_email: str,
    question_id: str,
    question_text: str,
    difficulty: str,
    tags: List[str],
    answer: str,
    score: float,
    feedback: str,
    is_correct: bool,
) -> None:
    """
    Store one assessment attempt as an embedding in ChromaDB.
    The text embedded = question + answer + feedback (rich context for retrieval).
    """
    vectorstore = get_vectorstore(COLLECTION_MEMORY)

    memory_text = (
        f"Question: {question_text}\n"
        f"Tags: {', '.join(tags)}\n"
        f"Difficulty: {difficulty}\n"
        f"Candidate Answer: {answer[:500]}\n"  # truncate very long answers
        f"Feedback: {feedback[:300]}\n"
        f"Score: {score}/10 | Correct: {is_correct}"
    )

    metadata = {
        "candidate":    candidate_email,
        "question_id":  question_id,
        "difficulty":   difficulty,
        "tags":         ",".join(tags),
        "score":        str(score),
        "is_correct":   str(is_correct),
        "timestamp":    datetime.datetime.utcnow().isoformat(),
    }

    # Use unique ID: candidate + question + timestamp to avoid overwrite
    doc_id = f"{candidate_email}_{question_id}_{datetime.datetime.utcnow().timestamp()}"
    vectorstore.add_texts(
        texts=[memory_text],
        metadatas=[metadata],
        ids=[doc_id],
    )
    logger.info(f"Stored memory for {candidate_email} | Q:{question_id} | Score:{score}")


# ── Retrieve Past Patterns ─────────────────────────────────────────────────────

def retrieve_candidate_history(
    candidate_email: str,
    query: str = "mistakes and weak areas",
    top_k: int = 10,
) -> List[Dict]:
    """
    Retrieve top_k most relevant past attempts for a candidate.
    Used as context for insight generation.
    """
    vectorstore = get_vectorstore(COLLECTION_MEMORY)

    results = vectorstore.similarity_search_with_relevance_scores(
        query=query,
        k=top_k,
        filter={"candidate": candidate_email},
    )

    history = []
    for doc, score in results:
        entry = {
            "text":     doc.page_content,
            "metadata": doc.metadata,
            "relevance": float(score),
        }
        history.append(entry)

    logger.info(f"Retrieved {len(history)} memory entries for {candidate_email}")
    return history


# ── Weakness Analysis ──────────────────────────────────────────────────────────

def generate_insights(candidate_email: str) -> Dict[str, Any]:
    """
    Full insight pipeline:
      1. Retrieve all relevant past attempts (RAG)
      2. LLM generates: weakness analysis, improvement plan, readiness prediction
    """
    history = retrieve_candidate_history(
        candidate_email,
        query="difficulty weak performance mistakes wrong answer",
        top_k=15,
    )

    if not history:
        return {
            "message": "No assessment history found. Complete some assessments first.",
            "has_data": False,
        }

    # Build rich context from retrieved entries
    context_parts = []
    for i, entry in enumerate(history[:10], 1):
        meta = entry["metadata"]
        context_parts.append(
            f"[Attempt {i}]\n"
            f"Difficulty: {meta.get('difficulty')} | Score: {meta.get('score')}/10\n"
            f"Tags: {meta.get('tags')}\n"
            f"Correct: {meta.get('is_correct')}\n"
            f"Content: {entry['text'][:400]}"
        )
    context = "\n\n".join(context_parts)

    llm = _get_llm()
    system_prompt = """You are a senior engineering mentor analyzing a candidate's interview performance.
Based ONLY on the provided assessment history, generate a comprehensive performance report.
Be specific, actionable, and evidence-based."""

    user_prompt = f"""CANDIDATE: {candidate_email}

RECENT ASSESSMENT HISTORY (retrieved from memory):
{context}

Generate a comprehensive analysis in this exact JSON format:
{{
  "overall_score": <0-100>,
  "readiness_level": "Not Ready | Needs Work | Almost Ready | Interview Ready",
  "weak_topics": ["topic1", "topic2"],
  "strong_topics": ["topic1", "topic2"],
  "recurring_mistakes": ["mistake1", "mistake2"],
  "improvement_plan": [
    {{"priority": "high", "action": "...", "topic": "..."}},
    {{"priority": "medium", "action": "...", "topic": "..."}}
  ],
  "readiness_prediction": "Narrative assessment of interview readiness with timeline...",
  "recommended_next_topics": ["topic1", "topic2", "topic3"]
}}"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    try:
        insights = json.loads(response.content)
    except json.JSONDecodeError:
        insights = {"raw_analysis": response.content}

    insights["has_data"] = True
    insights["history_entries_analyzed"] = len(history)
    return insights


# ── Weak Concept Retrieval (used by Adaptive Difficulty) ─────────────────────

def get_weak_concepts(candidate_email: str, top_k: int = 5) -> List[str]:
    """
    Retrieve topics where candidate consistently scored low.
    Returns list of topic strings for adaptive difficulty system.
    """
    history = retrieve_candidate_history(
        candidate_email,
        query="wrong answer incorrect low score failed",
        top_k=top_k * 2,
    )

    weak_topics = []
    for entry in history:
        meta = entry["metadata"]
        score = float(meta.get("score", 10))
        is_correct = meta.get("is_correct", "True") == "True"

        if score < 5.0 or not is_correct:
            tags = meta.get("tags", "").split(",")
            weak_topics.extend([t.strip() for t in tags if t.strip()])

    # Return most frequent weak topics
    from collections import Counter
    counts = Counter(weak_topics)
    return [topic for topic, _ in counts.most_common(top_k)]
