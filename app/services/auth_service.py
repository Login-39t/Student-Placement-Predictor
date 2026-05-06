"""
app/services/auth_service.py
-----------------------------
JWT authentication and bcrypt password hashing service.
"""

import logging
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Callable, Dict, Optional, Tuple

import bcrypt
import jwt
from flask import current_app, g, request

from app.utils.response import error_response

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  Password utilities
# ------------------------------------------------------------------ #

def hash_password(plain: str) -> str:
    """
    Hash a plaintext password with bcrypt.

    Args:
        plain: The user's plaintext password.

    Returns:
        A bcrypt-hashed password string (UTF-8 decoded).
    """
    salt = bcrypt.gensalt(rounds=12)
    hashed = bcrypt.hashpw(plain.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """
    Verify a plaintext password against a stored bcrypt hash.

    Args:
        plain:  The user-supplied plaintext password.
        hashed: The stored bcrypt hash string.

    Returns:
        True if the password matches, False otherwise.
    """
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except Exception:
        return False


# ------------------------------------------------------------------ #
#  JWT utilities
# ------------------------------------------------------------------ #

def create_token(user_id: str, email: str) -> str:
    """
    Create a signed JWT access token.

    Args:
        user_id: MongoDB ObjectId string for the user.
        email:   User email address (included in payload).

    Returns:
        Encoded JWT string.
    """
    secret = current_app.config["JWT_SECRET"]
    expiry = current_app.config["JWT_EXPIRY"]
    payload = {
        "sub": user_id,
        "email": email,
        "iat": datetime.now(tz=timezone.utc),
        "exp": datetime.now(tz=timezone.utc) + expiry,
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def decode_token(token: str) -> Optional[Dict[str, Any]]:
    """
    Decode and validate a JWT token.

    Args:
        token: The encoded JWT string.

    Returns:
        Decoded payload dict, or None if invalid/expired.
    """
    try:
        secret = current_app.config["JWT_SECRET"]
        return jwt.decode(token, secret, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        logger.info("JWT expired.")
        return None
    except jwt.InvalidTokenError as exc:
        logger.info("JWT invalid: %s", exc)
        return None


# ------------------------------------------------------------------ #
#  JWT middleware decorator
# ------------------------------------------------------------------ #

def jwt_required(fn: Callable) -> Callable:
    """
    Decorator to protect route handlers with JWT authentication.

    Reads the Authorization: Bearer <token> header.
    Sets g.current_user to the decoded payload on success.

    Usage:
        @predict_bp.route("/protected")
        @jwt_required
        def protected_route():
            user = g.current_user
            ...
    """
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return error_response("Missing or invalid Authorization header.", 401, "AUTH_REQUIRED")

        token = auth_header.split(" ", 1)[1]
        payload = decode_token(token)
        if payload is None:
            return error_response("Token is invalid or has expired.", 401, "TOKEN_INVALID")

        g.current_user = payload
        return fn(*args, **kwargs)

    return wrapper
