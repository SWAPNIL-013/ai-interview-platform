"""
services/resume_service.py — Direct LLM Resume Screening (no RAG).

Instead of chunking + ChromaDB retrieval, we:
  1. Parse the full resume text
  2. Pass it directly to the LLM alongside the JD
  3. One single LLM call — simpler, faster, equally accurate for typical resume sizes

RAG was overkill here: resumes are short (< 4000 tokens), no large corpus involved.
"""

import json
from typing import Dict, Any, List
from loguru import logger
from langchain_core.messages import HumanMessage, SystemMessage

from backend.utils.resume_parser import parse_resume_bytes
from backend.config import get_settings

settings = get_settings()


def _get_llm(temperature: float = 0.1):
    from backend.utils.llm_factory import get_llm
    return get_llm(temperature=temperature)


def analyze_resume_direct(
    resume_text: str,
    jd_text: str,
) -> Dict[str, Any]:
    """
    Direct LLM resume screening — full resume + JD in one prompt.
    Prompts are trimmed for Ollama to prevent timeout/OOM errors.
    """
    from backend.utils.llm_factory import trim_for_ollama
    from backend.config import get_settings
    cfg = get_settings()

    llm = _get_llm()

    # Trim inputs when using Ollama — keep JD shorter than resume
    if cfg.is_ollama:
        resume_trimmed = trim_for_ollama(resume_text, max_chars=2000)
        jd_trimmed     = trim_for_ollama(jd_text,     max_chars=1000)
    else:
        resume_trimmed = resume_text[:4000]
        jd_trimmed     = jd_text

    system_prompt = """You are a senior technical recruiter with 15 years of experience.
You are given a candidate's full resume and a job description.

Your task:
1. Read the resume carefully — every section counts
2. Extract required skills from the JD
3. Match them against the resume honestly
4. Score the candidate 0–100
5. Identify what's present and what's missing

Be specific. Reference exact technologies, companies, or project names from the resume.
Respond ONLY in valid JSON — no markdown, no prose outside the JSON."""

    user_prompt = f"""=== JOB DESCRIPTION ===
{jd_trimmed}

=== CANDIDATE RESUME ===
{resume_trimmed}

Respond in this exact JSON:
{{
  "match_score": <0-100 integer>,
  "required_skills": ["skill1", "skill2"],
  "matched_skills": ["skill1 (evidence: ...)"],
  "missing_skills": ["skill3"],
  "years_of_experience": <number or null>,
  "strongest_areas": ["area1", "area2"],
  "red_flags": ["flag1"] or [],
  "explanation": "2-3 sentence honest summary...",
  "hiring_recommendation": "Strong Match | Moderate Match | Weak Match | Not Suitable"
}}"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    raw = response.content.strip()
    # Strip markdown fences if LLM wraps response
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("JSON parse failed — returning raw LLM response")
        result = {"raw_response": response.content, "match_score": 0}

    logger.info(f"Resume analysis complete — score: {result.get('match_score', '?')}")
    return result


def analyze_resume_from_bytes(
    file_bytes: bytes,
    file_name: str,
    jd_text: str,
    candidate_email: str,
) -> Dict[str, Any]:
    """
    Full pipeline: parse file → extract text → direct LLM analysis.
    Returns analysis dict + raw resume text for storage.
    """
    resume_text = parse_resume_bytes(file_bytes, file_name)
    result = analyze_resume_direct(resume_text, jd_text)
    result["resume_text"] = resume_text
    result["candidate_email"] = candidate_email
    return result
