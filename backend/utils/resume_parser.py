"""
utils/resume_parser.py — Parses PDF/DOCX resumes into structured sections.

Sections extracted: skills, experience, projects, education, summary.
Uses regex heuristics — no LLM call needed at parse time.
"""

import re
import io
from typing import Dict, List
from loguru import logger

# Optional heavy imports — only loaded when needed
try:
    import PyPDF2
    _PDF_AVAILABLE = True
except ImportError:
    _PDF_AVAILABLE = False

try:
    from docx import Document as DocxDocument
    _DOCX_AVAILABLE = True
except ImportError:
    _DOCX_AVAILABLE = False


# ── Section header patterns ───────────────────────────────────────────────────
SECTION_PATTERNS = {
    "summary":    r"(summary|objective|profile|about)",
    "skills":     r"(skills|technical skills|core competencies|technologies)",
    "experience": r"(experience|work history|employment|professional experience)",
    "projects":   r"(projects|personal projects|side projects|portfolio)",
    "education":  r"(education|academic|qualifications|degrees)",
}


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract raw text from PDF bytes."""
    if not _PDF_AVAILABLE:
        raise ImportError("PyPDF2 not installed. Run: pip install PyPDF2")
    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract raw text from DOCX bytes."""
    if not _DOCX_AVAILABLE:
        raise ImportError("python-docx not installed. Run: pip install python-docx")
    doc = DocxDocument(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def parse_resume_bytes(file_bytes: bytes, file_name: str) -> str:
    """Dispatch to correct parser based on file extension."""
    name_lower = file_name.lower()
    if name_lower.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    elif name_lower.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    elif name_lower.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported resume format: {file_name}")


def split_into_sections(text: str) -> Dict[str, str]:
    """
    Heuristically split resume text into named sections.
    Returns dict: { section_name: section_text }
    Falls back to 'general' if no headers are found.
    """
    lines = text.splitlines()
    sections: Dict[str, List[str]] = {"general": []}
    current_section = "general"

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Check if this line is a section header
        matched_section = None
        for section, pattern in SECTION_PATTERNS.items():
            if re.search(pattern, stripped, re.IGNORECASE) and len(stripped) < 60:
                matched_section = section
                break

        if matched_section:
            current_section = matched_section
            if current_section not in sections:
                sections[current_section] = []
        else:
            sections[current_section].append(stripped)

    # Convert lists to strings, drop empty sections
    return {
        k: "\n".join(v)
        for k, v in sections.items()
        if v
    }


def create_resume_chunks(sections: Dict[str, str], candidate_email: str) -> List[Dict]:
    """
    Convert resume sections into LangChain-ready documents with metadata.
    Each chunk = one section, tagged with section name and candidate.
    """
    chunks = []
    for section_name, content in sections.items():
        if len(content.strip()) < 20:  # skip trivially short sections
            continue
        chunks.append({
            "text": content.strip(),
            "metadata": {
                "section":   section_name,
                "candidate": candidate_email,
                "source":    "resume",
            }
        })
    logger.info(f"Created {len(chunks)} resume chunks for {candidate_email}")
    return chunks
