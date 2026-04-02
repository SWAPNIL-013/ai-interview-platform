"""
rag/assessment_rag.py — Full RAG-based Technical Assessment Engine.

RAG usage:
  - Retrieve next question by difficulty + tag similarity
  - Retrieve hints from question rubric
  - Evaluate answer using retrieved rubric as grounding context
"""

import json
import os
from typing import Dict, List, Any, Optional
from loguru import logger
from langchain_core.messages import HumanMessage, SystemMessage

from backend.rag.chroma_client import get_vectorstore, COLLECTION_ASSESSMENT
from backend.config import get_settings

settings = get_settings()

# Path to the bundled DSA dataset
DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/dsa_questions.json")


def _get_llm(temperature: float = 0.3):
    from backend.utils.llm_factory import get_llm
    return get_llm(temperature=temperature)


# ── Dataset Loading ────────────────────────────────────────────────────────────

def load_dsa_questions() -> List[Dict]:
    """Load all DSA questions from the local JSON dataset."""
    with open(DATA_PATH, "r") as f:
        return json.load(f)


# ── Indexing ───────────────────────────────────────────────────────────────────

def index_dsa_questions() -> int:
    """
    One-time setup: embed all 100 DSA questions into ChromaDB.
    Each question's text + tags + rubric are embedded together.
    Idempotent — safe to call multiple times (skips if already indexed).
    """
    vectorstore = get_vectorstore(COLLECTION_ASSESSMENT)

    # Skip if already indexed
    existing = vectorstore._collection.count()
    if existing >= 100:
        logger.info(f"DSA questions already indexed ({existing} entries). Skipping.")
        return existing

    questions = load_dsa_questions()
    texts, metadatas, ids = [], [], []

    for q in questions:
        # Embed rich text: question + tags + rubric for better retrieval
        embed_text = (
            f"Title: {q['title']}\n"
            f"Tags: {', '.join(q['tags'])}\n"
            f"Difficulty: {q['difficulty']}\n"
            f"Question: {q['question']}\n"
            f"Rubric: {q['rubric']}"
        )
        texts.append(embed_text)
        metadatas.append({
            "question_id": q["id"],
            "title":       q["title"],
            "difficulty":  q["difficulty"],
            "tags":        ",".join(q["tags"]),
        })
        ids.append(q["id"])

    vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)
    logger.info(f"Indexed {len(questions)} DSA questions into ChromaDB")
    return len(questions)


# ── Question Retrieval ─────────────────────────────────────────────────────────

def retrieve_question(
    difficulty: str,
    topic_query: str,
    exclude_ids: Optional[List[str]] = None,
) -> Optional[Dict]:
    """
    Retrieve next question by:
      1. Semantic similarity to topic_query
      2. Metadata filter on difficulty
    Returns the full question dict from the dataset.
    """
    vectorstore = get_vectorstore(COLLECTION_ASSESSMENT)
    exclude_ids = exclude_ids or []

    results = vectorstore.similarity_search(
        query=topic_query,
        k=10,
        filter={"difficulty": difficulty},
    )

    # Load full question data for the best match not yet asked
    all_questions = {q["id"]: q for q in load_dsa_questions()}

    for doc in results:
        qid = doc.metadata.get("question_id")
        if qid and qid not in exclude_ids and qid in all_questions:
            logger.info(f"Retrieved question {qid} for difficulty={difficulty}")
            return all_questions[qid]

    # Fallback: any question at this difficulty not yet asked
    for qid, q in all_questions.items():
        if q["difficulty"] == difficulty and qid not in exclude_ids:
            return q

    return None


# ── Hint Generation ────────────────────────────────────────────────────────────

def get_hint(question_id: str, hint_level: int = 1) -> str:
    """
    Return a progressive hint for the question.
    hint_level 1: first hint, 2: second hint, 3: full guidance.
    """
    all_questions = {q["id"]: q for q in load_dsa_questions()}
    q = all_questions.get(question_id)

    if not q:
        return "Question not found."

    hints = q.get("hints", [])
    if hint_level <= len(hints):
        return hints[hint_level - 1]

    # Generate more detailed hint using LLM + rubric context
    llm = _get_llm()
    response = llm.invoke([
        SystemMessage(content="You are a coding interview coach. Give a helpful hint without revealing the full solution."),
        HumanMessage(content=(
            f"Question: {q['question']}\n"
            f"Rubric: {q['rubric']}\n"
            f"Provide hint level {hint_level}. Be progressively more specific."
        )),
    ])
    return response.content


# ── Answer Evaluation ──────────────────────────────────────────────────────────

def evaluate_answer(
    question_id: str,
    candidate_answer: str,
    hints_used: int = 0,
) -> Dict[str, Any]:
    """
    RAG-based answer evaluation:
      1. Retrieve question + rubric from dataset (grounding context)
      2. LLM evaluates against the rubric
      3. Returns score, feedback, and correctness
    """
    all_questions = {q["id"]: q for q in load_dsa_questions()}
    q = all_questions.get(question_id)

    if not q:
        return {"error": f"Question {question_id} not found"}

    llm = _get_llm()

    # Trim candidate answer for Ollama to prevent timeouts
    from backend.utils.llm_factory import trim_for_ollama
    from backend.config import get_settings
    cfg = get_settings()
    candidate_answer_display = (
        trim_for_ollama(candidate_answer, max_chars=1500)
        if cfg.is_ollama else candidate_answer
    )

    system_prompt = """You are an expert software engineer conducting a technical interview.
Evaluate the candidate's answer strictly against the provided rubric.
Be fair but rigorous. Penalize for wrong time complexity claims or missing edge cases.
Respond ONLY in the specified JSON format."""

    user_prompt = f"""QUESTION: {q['question']}

EXAMPLE: {q.get('example', 'N/A')}

GRADING RUBRIC:
{q['rubric']}

CANDIDATE'S ANSWER:
{candidate_answer_display}

HINTS USED: {hints_used} (deduct 1 point per hint used beyond first)

Evaluate and respond in this exact JSON:
{{
  "score": <0.0 to 10.0>,
  "is_correct": <true/false>,
  "time_complexity_correct": <true/false>,
  "edge_cases_handled": <true/false>,
  "strengths": ["strength1", "strength2"],
  "weaknesses": ["weakness1"],
  "feedback": "Detailed constructive feedback...",
  "optimal_approach": "Brief description of the optimal solution"
}}"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    try:
        result = json.loads(response.content)
    except json.JSONDecodeError:
        result = {
            "score": 5.0,
            "is_correct": False,
            "feedback": response.content,
            "raw": True,
        }

    result["question_id"] = question_id
    result["difficulty"]   = q["difficulty"]
    result["hints_used"]   = hints_used
    return result
