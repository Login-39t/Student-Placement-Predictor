"""
app/utils/response.py
---------------------
Standardized JSON response helpers.
Every API route should return via these helpers for consistent shape.
"""

from datetime import datetime
from typing import Any, Optional

from flask import jsonify, Response


def success_response(data: Any, status: int = 200, message: str = "success") -> Response:
    """
    Build a standardized success JSON response.

    Args:
        data:    Payload to include under the 'data' key.
        status:  HTTP status code (default 200).
        message: Short status message.

    Returns:
        Flask Response with JSON body and correct status code.
    """
    payload = {
        "status": "success",
        "message": message,
        "data": data,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
    return jsonify(payload), status


def error_response(
    message: str,
    status: int = 400,
    error_code: Optional[str] = None,
) -> Response:
    """
    Build a standardized error JSON response.

    Args:
        message:    Human-readable error description.
        status:     HTTP status code.
        error_code: Optional machine-readable error code string.

    Returns:
        Flask Response with JSON body and correct status code.
    """
    payload = {
        "status": "error",
        "error": error_code or f"HTTP_{status}",
        "message": message,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
    return jsonify(payload), status
