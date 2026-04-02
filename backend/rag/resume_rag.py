"""
rag/resume_rag.py — Lightweight Resume RAG pipeline.

Design philosophy (as per spec):
  - LLM extracts required skills from JD (one call)
  - ChromaDB similarity search retrieves ONLY relevant resume chunks
  - Second LLM call gets grounded context — no hallucination about skills
  - Total: 2 LLM calls max, all evidence-based
"""

from typing import List, Dict, Any
from loguru import logger
from langchain_core.messages import HumanMessage, SystemMessage

from backend.rag.chroma_client import get_vectorstore, COLLECTION_RESUME
from backend.utils.resume_parser import parse_resume_bytes, split_into_sections, create_resume_chunks
from backend.config import get_settings

settings = get_settings()


def _get_llm(temperature: float = 0.2):
    from backend.utils.llm_factory import get_llm
    return get_llm(temperature=temperature)


# ── 1. Indexing ────────────────────────────────────────────────────────────────

def index_resume(file_bytes: bytes, file_name: str, candidate_email: str) -> int:
    """
    Parse resume → split into sections → embed → store in ChromaDB.
    Returns number of chunks stored.
    """
    raw_text = parse_resume_bytes(file_bytes, file_name)
    sections  = split_into_sections(raw_text)
    chunks    = create_resume_chunks(sections, candidate_email)

    if not chunks:
        logger.warning(f"No chunks extracted from resume for {candidate_email}")
        return 0

    vectorstore = get_vectorstore(COLLECTION_RESUME)

    # Delete any old resume chunks for this candidate before re-indexing
    try:
        vectorstore._collection.delete(
            where={"candidate": candidate_email}
        )
        logger.info(f"Cleared old resume chunks for {candidate_email}")
    except Exception:
        pass  # first-time candidate — no old data

    texts     = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    vectorstore.add_texts(texts=texts, metadatas=metadatas)

    logger.info(f"Indexed {len(chunks)} resume chunks for {candidate_email}")
    return len(chunks)


# ── 2. JD Skill Extraction (LLM call #1) ─────────────────────────────────────

def extract_required_skills(jd_text: str) -> List[str]:
    """
    Use LLM to extract a clean list of required skills from the JD.
    Returns a list of skill strings.
    """
    llm = _get_llm()
    messages = [
        SystemMessage(content=(
            "You are a technical recruiter assistant. "
            "Extract ONLY the required technical and soft skills from the job description. "
            "Return a plain comma-separated list — no bullet points, no explanations."
        )),
        HumanMessage(content=f"Job Description:\n{jd_text}"),
    ]
    response = llm.invoke(messages)
    skills_raw = response.content.strip()
    skills = [s.strip() for s in skills_raw.split(",") if s.strip()]
    logger.info(f"Extracted {len(skills)} required skills from JD")
    return skills


# ── 3. Retrieve Relevant Resume Chunks ────────────────────────────────────────

def retrieve_resume_chunks(query: str, candidate_email: str, top_k: int = 5) -> List[Dict]:
    """
    Similarity search in ChromaDB filtered to this candidate.
    Returns top_k most relevant chunks with their metadata.
    """
    vectorstore = get_vectorstore(COLLECTION_RESUME)
    results = vectorstore.similarity_search_with_relevance_scores(
        query=query,
        k=top_k,
        filter={"candidate": candidate_email},
    )
    return [
        {"text": doc.page_content, "metadata": doc.metadata, "score": float(score)}
        for doc, score in results
    ]


# ── 4. Full Resume Analysis (LLM call #2) ─────────────────────────────────────

def analyze_resume(
    jd_text: str,
    candidate_email: str,
) -> Dict[str, Any]:
    """
    Full resume screening pipeline:
      1. Extract skills from JD
      2. Retrieve relevant resume chunks via RAG
      3. LLM generates grounded analysis
    """
    # Step A — extract required skills (LLM #1)
    required_skills = extract_required_skills(jd_text)
    query = "technical skills programming languages frameworks experience projects"

    # Step B — retrieve relevant chunks from ChromaDB
    chunks = retrieve_resume_chunks(query, candidate_email, top_k=6)

    if not chunks:
        return {
            "error": "No resume indexed for this candidate. Please upload a resume first.",
            "required_skills": required_skills,
        }

    # Step C — build grounded context
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Chunk {i} — Section: {chunk['metadata'].get('section', 'unknown')}]\n"
            f"{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    # Step D — LLM analysis grounded in retrieved chunks (LLM #2)
    llm = _get_llm()
    system_prompt = """You are an expert technical recruiter performing resume screening.
You will receive:
- Retrieved resume chunks (the ONLY evidence you may use)
- Required skills from the job description

Your task:
1. Score the candidate 0-100 for skill match
2. List matched skills (with evidence from chunks)
3. List missing skills
4. Write a concise evidence-based explanation

CRITICAL: Only reference information that appears in the provided chunks.
Do NOT invent or assume any experience not shown."""

    user_prompt = f"""REQUIRED SKILLS (from JD):
{', '.join(required_skills)}

RETRIEVED RESUME CHUNKS:
{context}

Respond in this exact JSON format:
{{
  "match_score": <0-100>,
  "matched_skills": ["skill1", "skill2"],
  "missing_skills": ["skill3", "skill4"],
  "explanation": "Evidence-based summary referencing specific chunks...",
  "hiring_recommendation": "Strong Match | Moderate Match | Weak Match"
}}"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    import json
    try:
        result = json.loads(response.content)
    except json.JSONDecodeError:
        # Fallback: return raw text if JSON parse fails
        result = {"raw_response": response.content}

    result["required_skills"] = required_skills
    result["chunks_used"] = len(chunks)
    return result
