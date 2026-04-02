"""
rag/roadmap_rag.py — Roadmap-Based Learning System.

Stores learning roadmap topics in ChromaDB.
RAG retrieves current progress and suggests next steps.
"""

import json
from typing import Dict, List, Any
from loguru import logger
from langchain_core.messages import HumanMessage, SystemMessage

from backend.rag.chroma_client import get_vectorstore, COLLECTION_ROADMAP
from backend.config import get_settings

settings = get_settings()

# ── Static Roadmap Definition ─────────────────────────────────────────────────

ROADMAP = {
    "beginner": [
        {"topic": "Arrays & Strings",        "description": "Basic array operations, string manipulation, two-pointer technique"},
        {"topic": "Linked Lists",             "description": "Singly/doubly linked lists, reversal, cycle detection"},
        {"topic": "Stacks & Queues",          "description": "Stack/queue implementation, valid parentheses, daily temperatures"},
        {"topic": "Binary Search",            "description": "Classic binary search, rotated arrays, search space reduction"},
        {"topic": "Hash Maps & Sets",         "description": "Frequency counting, two-sum, group anagrams"},
        {"topic": "Basic Recursion",          "description": "Factorial, Fibonacci, tree traversal basics"},
        {"topic": "Bit Manipulation",         "description": "AND/OR/XOR operations, single number, missing number"},
        {"topic": "Math Fundamentals",        "description": "Primes, GCD, palindrome number, power functions"},
    ],
    "intermediate": [
        {"topic": "Trees & BST",              "description": "DFS/BFS on trees, BST operations, LCA, validate BST"},
        {"topic": "Graphs (BFS/DFS)",         "description": "Graph traversal, connected components, number of islands"},
        {"topic": "Dynamic Programming I",    "description": "1D DP: climbing stairs, house robber, coin change, knapsack"},
        {"topic": "Sliding Window",           "description": "Variable/fixed window, minimum window substring, max sum subarray"},
        {"topic": "Heaps & Priority Queues",  "description": "Top-K problems, median finding, task scheduling"},
        {"topic": "Backtracking",             "description": "Permutations, subsets, N-queens, word search"},
        {"topic": "Tries",                    "description": "Trie implementation, word search, autocomplete"},
        {"topic": "Sorting Algorithms",       "description": "Merge sort, quicksort, counting sort, custom comparators"},
    ],
    "advanced": [
        {"topic": "Dynamic Programming II",   "description": "2D DP, interval DP, DP on trees, digit DP"},
        {"topic": "Advanced Graphs",          "description": "Dijkstra, Bellman-Ford, Floyd-Warshall, MST (Prim/Kruskal)"},
        {"topic": "Segment Trees",            "description": "Range queries, lazy propagation, range updates"},
        {"topic": "Union-Find",               "description": "Path compression, union by rank, cycle detection, MST"},
        {"topic": "Monotonic Stack/Deque",    "description": "Largest rectangle, sliding window maximum, next greater element"},
        {"topic": "System Design Basics",     "description": "LRU cache, design Twitter, serialize/deserialize tree"},
        {"topic": "Concurrency Patterns",     "description": "Producer-consumer, thread-safe data structures"},
        {"topic": "Advanced String Algorithms","description": "KMP, Rabin-Karp, Z-algorithm, suffix arrays"},
    ],
}


def _get_llm(temperature: float = 0.3):
    from backend.utils.llm_factory import get_llm
    return get_llm(temperature=temperature)


# ── Index Roadmap Topics ───────────────────────────────────────────────────────

def index_roadmap_topics() -> int:
    """Embed all roadmap topics into ChromaDB. Idempotent."""
    vectorstore = get_vectorstore(COLLECTION_ROADMAP)

    existing = vectorstore._collection.count()
    if existing >= 24:
        logger.info(f"Roadmap already indexed ({existing} topics). Skipping.")
        return existing

    texts, metadatas, ids = [], [], []
    for stage, topics in ROADMAP.items():
        for topic_info in topics:
            texts.append(f"{topic_info['topic']}: {topic_info['description']}")
            metadatas.append({
                "stage": stage,
                "topic": topic_info["topic"],
            })
            ids.append(f"roadmap_{stage}_{topic_info['topic'].replace(' ', '_')}")

    vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)
    logger.info(f"Indexed {len(texts)} roadmap topics")
    return len(texts)


# ── Progress Retrieval ─────────────────────────────────────────────────────────

def get_roadmap_progress(
    candidate_email: str,
    db_session,
) -> Dict[str, Any]:
    """
    Retrieve candidate's roadmap progress from SQLite.
    Returns structured progress by stage.
    """
    from backend.models.roadmap import RoadmapProgress

    rows = db_session.query(RoadmapProgress).filter(
        RoadmapProgress.candidate_id == candidate_email
    ).all()

    completed  = [r for r in rows if r.is_completed]
    in_progress = [r for r in rows if not r.is_completed and r.score > 0]

    progress = {
        "total_topics":     sum(len(t) for t in ROADMAP.values()),
        "completed_count":  len(completed),
        "stages": {},
    }

    for stage, topics in ROADMAP.items():
        stage_rows = [r for r in rows if r.stage == stage]
        completed_topics = [r.topic for r in stage_rows if r.is_completed]
        progress["stages"][stage] = {
            "total":     len(topics),
            "completed": len(completed_topics),
            "topics":    [
                {
                    "topic":     t["topic"],
                    "completed": t["topic"] in completed_topics,
                    "score":     next((r.score for r in stage_rows if r.topic == t["topic"]), 0),
                }
                for t in topics
            ],
        }

    return progress


# ── Suggest Next Steps (RAG) ──────────────────────────────────────────────────

def suggest_next_steps(
    candidate_email: str,
    current_stage: str,
    completed_topics: List[str],
    weak_topics: List[str],
) -> Dict[str, Any]:
    """
    Use RAG to retrieve relevant roadmap topics, then LLM generates
    personalized next-step recommendations.
    """
    vectorstore = get_vectorstore(COLLECTION_ROADMAP)

    # Build query from weak topics or current stage progression
    query = " ".join(weak_topics) if weak_topics else f"next steps after {current_stage}"

    retrieved = vectorstore.similarity_search(
        query=query,
        k=6,
        filter={"stage": current_stage},
    )

    # Build context of available (not completed) topics
    context_items = []
    for doc in retrieved:
        topic = doc.metadata.get("topic", "")
        if topic not in completed_topics:
            context_items.append(f"- {topic}: {doc.page_content}")

    if not context_items:
        context_items = [f"- {t['topic']}: {t['description']}"
                        for t in ROADMAP.get(current_stage, [])
                        if t["topic"] not in completed_topics]

    context = "\n".join(context_items[:5])

    llm = _get_llm()
    response = llm.invoke([
        SystemMessage(content="You are a coding interview mentor. Give concise, actionable study recommendations."),
        HumanMessage(content=(
            f"Candidate stage: {current_stage}\n"
            f"Completed topics: {', '.join(completed_topics) or 'None yet'}\n"
            f"Weak areas: {', '.join(weak_topics) or 'None identified'}\n\n"
            f"Available topics to study:\n{context}\n\n"
            f"Recommend the top 3 next topics with brief study tips. "
            f"Respond in JSON: {{\"recommendations\": [{{\"topic\": ..., \"reason\": ..., \"study_tips\": ...}}]}}"
        )),
    ])

    try:
        result = json.loads(response.content)
    except json.JSONDecodeError:
        result = {"recommendations": [], "raw": response.content}

    result["current_stage"]     = current_stage
    result["completed_count"]   = len(completed_topics)
    return result
