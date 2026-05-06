"""
app/api/v1/history.py
---------------------
Blueprint for session history and user feedback endpoints.

Routes:
    GET  /api/v1/history/<session_id>  — Fetch past predictions for a session
    POST /api/v1/feedback              — Submit feedback on a prediction
"""

import logging

from bson import ObjectId
from flask import Blueprint, request
from pydantic import ValidationError

from app.extensions import get_db, limiter
from app.models.db_models import FeedbackDocument
from app.models.schemas import FeedbackRequest
from app.utils.response import error_response, success_response

history_bp = Blueprint("history", __name__)
logger = logging.getLogger(__name__)


@history_bp.route("/history/<string:session_id>", methods=["GET"])
@limiter.limit("60 per minute")
def get_history(session_id: str):
    """
    Retrieve all past predictions for a given session UUID.

    Args:
        session_id: Client-generated UUID string.

    Returns:
        200: List of prediction documents sorted newest-first.
        404: No predictions found for this session.
        503: Database unavailable.
    """
    db = get_db()
    if db is None:
        return error_response("Database not available — history is disabled.", 503, "DB_UNAVAILABLE")

    try:
        cursor = (
            db["predictions"]
            .find(
                {"session_id": session_id},
                {"_id": 0},  # exclude MongoDB internal ID from response
            )
            .sort("timestamp", -1)
            .limit(50)
        )
        docs = list(cursor)

        # Convert datetime objects to ISO strings for JSON serialization
        for doc in docs:
            ts = doc.get("timestamp")
            if ts and not isinstance(ts, str):
                doc["timestamp"] = ts.isoformat() + "Z"

        if not docs:
            return success_response([], 200, "No predictions found for this session")

        return success_response(docs, 200, f"{len(docs)} prediction(s) found")

    except Exception as exc:
        logger.exception("History fetch error for session %s: %s", session_id, exc)
        return error_response("Failed to fetch history.", 500)


@history_bp.route("/feedback", methods=["POST"])
@limiter.limit("30 per minute")
def submit_feedback():
    """
    Submit user feedback on a prediction result.

    Request Body (JSON):
        session_id (str), prediction_id (str, optional),
        rating (int 1-5), was_accurate (bool), comment (str, optional)

    Returns:
        201: Feedback saved confirmation.
        400: Validation error.
        503: Database unavailable.
    """
    body = request.get_json(silent=True)
    if not body:
        return error_response("Request body must be valid JSON.", 400)

    try:
        req = FeedbackRequest(**body)
    except ValidationError as exc:
        errors = exc.errors()
        msg = errors[0].get("msg", "Invalid input") if errors else "Invalid input"
        return error_response(f"Validation error: {msg}", 400, "VALIDATION_ERROR")

    db = get_db()
    if db is None:
        # Accept feedback gracefully even without DB (just log it)
        logger.info(
            "Feedback received (no DB): session=%s, rating=%d, accurate=%s",
            req.session_id, req.rating, req.was_accurate,
        )
        return success_response({"saved": False, "reason": "offline_mode"}, 201, "Feedback noted")

    try:
        doc = FeedbackDocument(
            session_id=req.session_id,
            prediction_id=req.prediction_id,
            rating=req.rating,
            was_accurate=req.was_accurate,
            comment=req.comment,
        )
        result = db["feedback"].insert_one(doc.to_dict())
        logger.info("Feedback saved: %s (session=%s)", result.inserted_id, req.session_id)
        return success_response({"saved": True}, 201, "Thank you for your feedback!")

    except Exception as exc:
        logger.exception("Feedback save error: %s", exc)
        return error_response("Failed to save feedback.", 500)
