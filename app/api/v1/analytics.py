"""
app/api/v1/analytics.py
------------------------
Blueprint for analytics, health-check, and leaderboard endpoints.

Routes:
    GET /api/v1/analytics/summary  — Aggregate placement stats
    GET /api/v1/analytics/model    — Model comparison info
    GET /api/v1/health             — DB + model health
    GET /api/v1/leaderboard        — Top 10 student profiles
"""

import logging

from flask import Blueprint

from app.services.analytics_service import (
    get_db_status,
    get_leaderboard,
    get_model_info,
    get_summary,
)
from app.services.prediction_service import is_model_loaded
from app.utils.response import success_response

analytics_bp = Blueprint("analytics", __name__)
logger = logging.getLogger(__name__)


@analytics_bp.route("/analytics/summary", methods=["GET"])
def summary():
    """
    Return aggregate placement statistics from the predictions collection.

    Returns:
        200: Dict with placement rate, avg scores, role distribution.
    """
    data = get_summary()
    return success_response(data)


@analytics_bp.route("/analytics/model", methods=["GET"])
def model_info():
    """
    Return model comparison table and current best model info.

    Returns:
        200: model_comparison.json content.
    """
    data = get_model_info()
    return success_response(data)


@analytics_bp.route("/health", methods=["GET"])
def health():
    """
    Check API health: DB connection status and model availability.

    Returns:
        200: Health status dict.
    """
    db_status = get_db_status()
    model_ready = is_model_loaded()

    payload = {
        "status": "healthy" if model_ready else "degraded",
        "database": db_status,
        "model_loaded": model_ready,
    }
    return success_response(payload)


@analytics_bp.route("/leaderboard", methods=["GET"])
def leaderboard():
    """
    Return the top 10 highest-probability student profiles (anonymized).

    Returns:
        200: List of ranked student profile summaries.
    """
    data = get_leaderboard()
    return success_response(data)
