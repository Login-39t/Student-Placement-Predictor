"""
app/utils/validators.py
-----------------------
Input sanitization helpers used across API routes.
"""

import re
from typing import List


ALLOWED_EXTENSIONS: List[str] = [".pdf"]

# Strip common HTML tags and SQL injection patterns
_HTML_RE = re.compile(r"<[^>]+>")
_SQL_RE = re.compile(r"(--|;|/\*|\*/|xp_|0x)", re.IGNORECASE)


def sanitize_string(value: str) -> str:
    """
    Remove HTML tags and basic SQL injection sequences from a string.

    Args:
        value: Raw user-supplied string.

    Returns:
        Sanitized string, stripped of leading/trailing whitespace.
    """
    cleaned = _HTML_RE.sub("", value)
    cleaned = _SQL_RE.sub("", cleaned)
    return cleaned.strip()


def validate_file_extension(filename: str) -> bool:
    """
    Check that a filename has an allowed extension.

    Args:
        filename: The uploaded filename (e.g. 'resume.pdf').

    Returns:
        True if the extension is whitelisted, False otherwise.
    """
    if not filename or "." not in filename:
        return False
    ext = "." + filename.rsplit(".", 1)[-1].lower()
    return ext in ALLOWED_EXTENSIONS


def clamp(value: float, min_val: float, max_val: float) -> float:
    """
    Clamp a numeric value between min and max bounds.

    Args:
        value:   Input number.
        min_val: Minimum allowed value.
        max_val: Maximum allowed value.

    Returns:
        Clamped float.
    """
    return max(min_val, min(max_val, value))
