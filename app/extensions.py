"""
app/extensions.py
-----------------
Singleton initialization for all Flask extensions.
Imported by the app factory to avoid circular imports.
"""

import logging
import os
from typing import Optional

from flask import Flask
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from pymongo import MongoClient
from pymongo.database import Database

logger = logging.getLogger(__name__)

# Global extension instances
limiter: Limiter = Limiter(key_func=get_remote_address)
_mongo_client: Optional[MongoClient] = None
_db: Optional[Database] = None


def init_extensions(app: Flask) -> None:
    """
    Initialize all Flask extensions with the given app instance.

    Args:
        app: The Flask application instance.
    """
    global _mongo_client, _db

    # --- CORS ---
    allowed_origins = app.config.get("ALLOWED_ORIGINS", ["*"])
    CORS(app, origins=allowed_origins, supports_credentials=True)

    # --- Rate Limiter ---
    limiter.init_app(app)

    # --- MongoDB (optional) ---
    mongo_uri = app.config.get("MONGO_URI", "")
    db_name = app.config.get("DB_NAME", "placement_db")

    if mongo_uri:
        try:
            _mongo_client = MongoClient(
                mongo_uri,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
            )
            _db = _mongo_client[db_name]

            # Create indexes for efficient querying
            _db["predictions"].create_index([("session_id", 1)])
            _db["predictions"].create_index([("timestamp", -1)])
            _db["predictions"].create_index([("placed", 1)])
            _db["users"].create_index([("email", 1)], unique=True)
            logger.info("MongoDB indexes created.")
        except Exception as exc:
            logger.warning("MongoDB init failed: %s — offline mode active.", exc)
            _mongo_client = None
            _db = None
    else:
        logger.warning("MONGO_URI not set — running without database persistence.")


def get_db() -> Optional[Database]:
    """
    Return the active MongoDB database instance.

    Returns:
        The pymongo Database object, or None if not configured.
    """
    return _db


def get_client() -> Optional[MongoClient]:
    """
    Return the active MongoClient instance.

    Returns:
        The pymongo MongoClient, or None if not configured.
    """
    return _mongo_client
