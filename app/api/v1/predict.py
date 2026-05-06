"""
app/api/v1/predict.py
---------------------
Blueprint for prediction and resume parsing endpoints.

Routes:
    POST /api/v1/predict       — Run ML inference
    POST /api/v1/parse_resume  — Parse uploaded PDF resume
"""

import logging
from datetime import datetime

from flask import Blueprint, request
from pydantic import ValidationError

from app.extensions import get_db, limiter
from app.models.db_models import PredictionDocument, ResumeDocument
from app.models.schemas import PredictRequest
from app.services.prediction_service import run_inference
from app.services.resume_service import parse_resume
from app.utils.response import error_response, success_response
from app.utils.validators import validate_file_extension

predict_bp = Blueprint("predict", __name__)
logger = logging.getLogger(__name__)


@predict_bp.route("/predict", methods=["POST"])
@limiter.limit("100 per minute")
def predict():
    """
    Run student placement prediction using the best trained ML model.

    Request Body (JSON):
        cgpa, iq, internships, communication_skill, dsa_score,
        core_cs_score, projects_completed, hackathons_won,
        aptitude_score, session_id (optional)

    Returns:
        200: Prediction result with probability, feedback, roles, tiers.
        400: Validation error.
        500: Model not loaded.
    """
    body = request.get_json(silent=True)
    if not body:
        return error_response("Request body must be valid JSON.", 400)

    # Pydantic validation
    try:
        req = PredictRequest(**body)
    except ValidationError as exc:
        errors = exc.errors()
        first = errors[0] if errors else {}
        return error_response(
            f"Validation error: {first.get('msg', 'invalid input')}",
            400,
            "VALIDATION_ERROR",
        )

    try:
        result = run_inference(req.model_dump())
    except FileNotFoundError as exc:
        return error_response(str(exc), 503, "MODEL_NOT_READY")
    except Exception as exc:
        logger.exception("Inference error: %s", exc)
        return error_response("Prediction failed. Please try again.", 500)

    # Persist to MongoDB (non-blocking; failures are logged, not raised)
    session_id = req.session_id or "anonymous"
    _save_prediction(result, session_id)

    result["session_id"] = session_id
    return success_response(result, 200, "Prediction successful")


@predict_bp.route("/parse_resume", methods=["POST"])
@limiter.limit("30 per minute")
def parse_resume_route():
    """
    Parse a PDF resume and extract student feature values.

    Request:
        multipart/form-data with file field 'resume'.

    Returns:
        200: Parsed fields dict ready for auto-fill in the UI.
        400: No file, wrong format.
        500: Parsing error.
    """
    if "resume" not in request.files:
        return error_response("No file uploaded. Use form-data field 'resume'.", 400)

    file = request.files["resume"]
    if file.filename == "":
        return error_response("No file selected.", 400)

    if not validate_file_extension(file.filename):
        return error_response("Only PDF files are accepted.", 400, "INVALID_FILE_TYPE")

    try:
        result = parse_resume(file, file.filename)
    except Exception as exc:
        logger.exception("Resume parsing error: %s", exc)
        return error_response("Failed to parse resume.", 500)

    # Optionally persist to MongoDB
    session_id = request.form.get("session_id", "anonymous")
    _save_resume(result, session_id)

    return success_response(
        {"parsed_fields": result["parsed_fields"]},
        200,
        "Resume parsed successfully",
    )


def _save_prediction(result: dict, session_id: str) -> None:
    """Persist prediction result to MongoDB predictions collection."""
    db = get_db()
    if db is None:
        return
    try:
        doc = PredictionDocument(
            session_id=session_id,
            placed=result["placed"],
            probability=result["probability"],
            user_metrics=result["user_metrics"],
            baseline_metrics=result.get("baseline_metrics", {}),
            actionable_feedback=result.get("actionable_feedback", []),
            recommended_roles=result.get("recommended_roles", []),
            company_tiers=result.get("company_tiers", []),
            model_name=result.get("model_used", "unknown"),
        )
        db["predictions"].insert_one(doc.to_dict())
    except Exception as exc:
        logger.warning("Failed to save prediction to DB: %s", exc)


def _save_resume(result: dict, session_id: str) -> None:
    """Persist parsed resume to MongoDB resumes collection (dedup by hash)."""
    db = get_db()
    if db is None:
        return
    try:
        file_hash = result.get("file_hash", "")
        # Dedup check
        if db["resumes"].find_one({"file_hash": file_hash}):
            logger.info("Duplicate resume detected (hash=%s). Skipping insert.", file_hash)
            return
        doc = ResumeDocument(
            session_id=session_id,
            file_hash=file_hash,
            filename=result.get("filename", ""),
            parsed_fields=result.get("parsed_fields", {}),
            raw_text=result.get("raw_text", ""),
        )
        db["resumes"].insert_one(doc.to_dict())
    except Exception as exc:
        logger.warning("Failed to save resume to DB: %s", exc)
