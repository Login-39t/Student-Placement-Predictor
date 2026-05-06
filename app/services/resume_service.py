"""
app/services/resume_service.py
-------------------------------
PDF resume parsing service.
Extracts student feature values from uploaded PDF resumes using regex
heuristics and keyword matching. Saves parsed results to MongoDB.
"""

import hashlib
import logging
import re
from typing import Any, Dict, Optional

import pdfplumber

logger = logging.getLogger(__name__)


def hash_file(file_bytes: bytes) -> str:
    """
    Compute a SHA-256 hash of file bytes for deduplication.

    Args:
        file_bytes: Raw bytes of the uploaded file.

    Returns:
        Hex-encoded SHA-256 digest string.
    """
    return hashlib.sha256(file_bytes).hexdigest()


def extract_text_from_pdf(file_obj: Any) -> str:
    """
    Extract all text from a PDF file object using pdfplumber.

    Args:
        file_obj: A file-like object (e.g. Flask request.files entry).

    Returns:
        Concatenated text from all pages, or empty string on failure.
    """
    text = ""
    try:
        with pdfplumber.open(file_obj) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as exc:
        logger.warning("pdfplumber extraction error: %s", exc)
    return text


def parse_resume(file_obj: Any, filename: str) -> Dict[str, Any]:
    """
    Parse a PDF resume and extract structured student feature values.

    Heuristics used:
    - CGPA: regex on common patterns like "CGPA: 8.5" or "GPA 9.0"
    - DSA / Core CS: keyword frequency scoring
    - Internships: count of "intern" / "internship" keyword mentions
    - Hackathons: count of "hackathon" mentions
    - Projects: count of "project" section mentions
    - Communication: soft-skill keyword presence
    - Aptitude: defaults to 70 (not typically in resumes)
    - IQ: defaults to 105

    Args:
        file_obj: File-like object for the PDF.
        filename: Original filename, used for dedup hash.

    Returns:
        Dict with 'parsed_fields' (feature values), 'file_hash', 'raw_text'.
    """
    raw_bytes: bytes = file_obj.read()
    file_hash: str = hash_file(raw_bytes)

    # Reset stream position for pdfplumber
    import io
    text: str = extract_text_from_pdf(io.BytesIO(raw_bytes))
    text_lower: str = text.lower()

    # ------------------------------------------------------------------ #
    #  CGPA extraction
    # ------------------------------------------------------------------ #
    cgpa: float = 7.5  # default
    cgpa_patterns = [
        r"cgpa[\s:]*([4-9]\.\d{1,2}|10\.0)",
        r"gpa[\s:]*([4-9]\.\d{1,2}|10\.0)",
        r"([8-9]\.\d{1,2}|10\.0)\s*/\s*10",
    ]
    for pattern in cgpa_patterns:
        m = re.search(pattern, text_lower)
        if m:
            try:
                cgpa = float(m.group(1))
                break
            except ValueError:
                pass

    # ------------------------------------------------------------------ #
    #  DSA / Core CS keyword scoring
    # ------------------------------------------------------------------ #
    dsa_keywords = [
        "data structure", "algorithm", "leetcode", "dynamic programming",
        "tree", "graph", "array", "competitive programming", "codeforces",
        "binary search", "recursion", "sorting",
    ]
    core_cs_keywords = [
        "operating system", "dbms", "database", "sql", "computer network",
        "system design", "mongodb", "mysql", "postgresql", "redis",
        "process scheduling", "deadlock",
    ]

    dsa_matches = sum(1 for kw in dsa_keywords if kw in text_lower)
    core_cs_matches = sum(1 for kw in core_cs_keywords if kw in text_lower)

    dsa_score = min(100.0, 40.0 + dsa_matches * 8.0)
    core_cs_score = min(100.0, 40.0 + core_cs_matches * 8.0)

    # ------------------------------------------------------------------ #
    #  Internships
    # ------------------------------------------------------------------ #
    intern_matches = len(re.findall(r"\bintern\b|\binternship\b", text_lower))
    internships = min(4, max(0, intern_matches // 2))

    # ------------------------------------------------------------------ #
    #  Hackathons
    # ------------------------------------------------------------------ #
    hackathon_matches = len(re.findall(r"hackathon", text_lower))
    hackathons_won = min(3, hackathon_matches)

    # ------------------------------------------------------------------ #
    #  Projects
    # ------------------------------------------------------------------ #
    project_count = text_lower.count("project")
    projects_completed = min(8, max(1, project_count // 2))

    # ------------------------------------------------------------------ #
    #  Communication / soft skills
    # ------------------------------------------------------------------ #
    soft_skills = ["leadership", "communication", "team", "managed", "presented", "organized", "collaborated"]
    soft_matches = sum(1 for kw in soft_skills if kw in text_lower)
    communication_skill = min(10, 5 + soft_matches)

    parsed_fields: Dict[str, Any] = {
        "cgpa": round(cgpa, 2),
        "iq": 105,
        "internships": internships,
        "communication_skill": communication_skill,
        "dsa_score": round(dsa_score, 1),
        "core_cs_score": round(core_cs_score, 1),
        "projects_completed": projects_completed,
        "hackathons_won": hackathons_won,
        "aptitude_score": 70.0,
    }

    logger.info(
        "Parsed resume '%s' | CGPA=%.2f | DSA=%.0f | CoreCS=%.0f | Interns=%d",
        filename, cgpa, dsa_score, core_cs_score, internships,
    )

    return {
        "parsed_fields": parsed_fields,
        "file_hash": file_hash,
        "raw_text": text[:5000],  # Store first 5 KB of text
        "filename": filename,
    }
