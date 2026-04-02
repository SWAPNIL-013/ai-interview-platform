"""
services/adaptive_difficulty.py — Adaptive Difficulty System.

Logic-based (not pure LLM) as per spec:
  - Score > threshold → increase difficulty
  - Repeated mistakes → decrease difficulty
  - Uses RAG (memory_rag) to fetch weak concepts for question selection
"""

from typing import Tuple, List
from loguru import logger

# Difficulty ordering
DIFFICULTY_ORDER = ["easy", "intermediate", "medium", "hard"]
DIFFICULTY_LEVELS = ["easy", "medium", "hard"]  # simplified 3-tier

# Thresholds
INCREASE_THRESHOLD = 7.5   # score > 7.5 → move up
DECREASE_THRESHOLD = 4.0   # score < 4.0 → move down
CONSECUTIVE_FAILURES = 2   # 2 consecutive fails → drop difficulty


def calculate_next_difficulty(
    current_difficulty: str,
    recent_scores: List[float],
    recent_correct: List[bool],
) -> Tuple[str, str]:
    """
    Pure logic function — determines next question difficulty.

    Args:
        current_difficulty: "easy" | "medium" | "hard"
        recent_scores:      last 3 scores (0–10)
        recent_correct:     last 3 correctness flags

    Returns:
        (new_difficulty, reason)
    """
    if not recent_scores:
        return current_difficulty, "No history — maintaining current difficulty"

    avg_score       = sum(recent_scores) / len(recent_scores)
    recent_failures = sum(1 for c in recent_correct[-2:] if not c)  # last 2 attempts

    idx = DIFFICULTY_LEVELS.index(current_difficulty) if current_difficulty in DIFFICULTY_LEVELS else 0

    # Rule 1: Consecutive failures → decrease
    if recent_failures >= CONSECUTIVE_FAILURES and idx > 0:
        new_difficulty = DIFFICULTY_LEVELS[idx - 1]
        reason = f"2 consecutive failures detected — reducing to {new_difficulty}"
        logger.info(f"Adaptive: {current_difficulty} → {new_difficulty} (failures)")
        return new_difficulty, reason

    # Rule 2: High average score → increase
    if avg_score >= INCREASE_THRESHOLD and idx < len(DIFFICULTY_LEVELS) - 1:
        new_difficulty = DIFFICULTY_LEVELS[idx + 1]
        reason = f"Strong performance (avg {avg_score:.1f}) — advancing to {new_difficulty}"
        logger.info(f"Adaptive: {current_difficulty} → {new_difficulty} (high score)")
        return new_difficulty, reason

    # Rule 3: Low average score (not catastrophic) → decrease
    if avg_score < DECREASE_THRESHOLD and idx > 0:
        new_difficulty = DIFFICULTY_LEVELS[idx - 1]
        reason = f"Low performance (avg {avg_score:.1f}) — reverting to {new_difficulty}"
        logger.info(f"Adaptive: {current_difficulty} → {new_difficulty} (low score)")
        return new_difficulty, reason

    # Rule 4: Maintain current difficulty
    reason = f"Maintaining {current_difficulty} (avg score: {avg_score:.1f})"
    return current_difficulty, reason


def get_topic_query_for_session(
    candidate_email: str,
    current_difficulty: str,
    use_weak_topics: bool = True,
) -> str:
    """
    Build a topic query string for RAG question retrieval.
    If use_weak_topics, biases toward candidate's weak areas.
    """
    if use_weak_topics:
        from backend.rag.memory_rag import get_weak_concepts
        weak = get_weak_concepts(candidate_email, top_k=3)
        if weak:
            query = f"{current_difficulty} {' '.join(weak)}"
            logger.info(f"Topic query with weak areas: {query}")
            return query

    # Default: retrieve by difficulty only
    defaults = {
        "easy":   "arrays strings basic data structures fundamentals",
        "medium": "dynamic programming graphs trees sliding window",
        "hard":   "advanced algorithms optimization complex data structures",
    }
    return defaults.get(current_difficulty, "algorithms data structures")
