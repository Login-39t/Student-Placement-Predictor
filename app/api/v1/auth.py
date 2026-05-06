"""
app/api/v1/auth.py
------------------
Blueprint for JWT-based authentication.

Routes:
    POST /api/v1/auth/register  — Create new user account
    POST /api/v1/auth/login     — Authenticate and return JWT
"""

import logging

from flask import Blueprint, request
from pydantic import ValidationError

from app.extensions import get_db, limiter
from app.models.db_models import UserDocument
from app.models.schemas import LoginRequest, RegisterRequest
from app.services.auth_service import create_token, hash_password, verify_password
from app.utils.response import error_response, success_response

auth_bp = Blueprint("auth", __name__)
logger = logging.getLogger(__name__)


@auth_bp.route("/register", methods=["POST"])
@limiter.limit("10 per minute")
def register():
    """
    Register a new user account.

    Request Body (JSON):
        name (str), email (str), password (str, min 8 chars, 1 upper, 1 digit)

    Returns:
        201: Success message.
        400: Validation error or email already registered.
        503: Database unavailable.
    """
    body = request.get_json(silent=True)
    if not body:
        return error_response("Request body must be valid JSON.", 400)

    try:
        req = RegisterRequest(**body)
    except ValidationError as exc:
        errors = exc.errors()
        msg = errors[0].get("msg", "Invalid input") if errors else "Invalid input"
        return error_response(f"Validation error: {msg}", 400, "VALIDATION_ERROR")

    db = get_db()
    if db is None:
        return error_response("Database not available.", 503, "DB_UNAVAILABLE")

    # Check for duplicate email
    if db["users"].find_one({"email": req.email}):
        return error_response("An account with this email already exists.", 409, "EMAIL_TAKEN")

    doc = UserDocument(
        name=req.name,
        email=req.email,
        password_hash=hash_password(req.password),
    )
    db["users"].insert_one(doc.to_dict())
    logger.info("New user registered: %s", req.email)

    return success_response({"email": req.email}, 201, "Account created successfully")


@auth_bp.route("/login", methods=["POST"])
@limiter.limit("20 per minute")
def login():
    """
    Authenticate a user and return a JWT access token.

    Request Body (JSON):
        email (str), password (str)

    Returns:
        200: Dict with access_token and expiry.
        401: Invalid credentials.
        503: Database unavailable.
    """
    body = request.get_json(silent=True)
    if not body:
        return error_response("Request body must be valid JSON.", 400)

    try:
        req = LoginRequest(**body)
    except ValidationError as exc:
        errors = exc.errors()
        msg = errors[0].get("msg", "Invalid input") if errors else "Invalid input"
        return error_response(f"Validation error: {msg}", 400, "VALIDATION_ERROR")

    db = get_db()
    if db is None:
        return error_response("Database not available.", 503, "DB_UNAVAILABLE")

    user = db["users"].find_one({"email": req.email})
    if not user or not verify_password(req.password, user.get("password_hash", "")):
        return error_response("Invalid email or password.", 401, "INVALID_CREDENTIALS")

    token = create_token(str(user["_id"]), user["email"])
    logger.info("User logged in: %s", req.email)

    return success_response(
        {"access_token": token, "token_type": "bearer"},
        200,
        "Login successful",
    )
