"""
config.py
---------
Flask configuration classes for Development, Production, and Testing.
All secrets are loaded from environment variables via python-dotenv.
"""

import os
from datetime import timedelta
from dotenv import load_dotenv

# Load .env file into environment (only affects local dev; Render/Railway set envvars natively)
load_dotenv()


class Config:
    """Base configuration shared across all environments."""

    # --- Flask Core ---
    SECRET_KEY: str = os.environ.get("FLASK_SECRET_KEY", "dev-fallback-secret-change-in-prod")
    JSON_SORT_KEYS: bool = False

    # --- MongoDB ---
    MONGO_URI: str = os.environ.get("MONGO_URI", "")
    DB_NAME: str = os.environ.get("DB_NAME", "placement_db")

    # --- JWT ---
    JWT_SECRET: str = os.environ.get("JWT_SECRET", "jwt-fallback-secret")
    JWT_EXPIRY_HOURS: int = int(os.environ.get("JWT_EXPIRY_HOURS", 24))
    JWT_EXPIRY: timedelta = timedelta(hours=JWT_EXPIRY_HOURS)

    # --- Rate Limiting ---
    RATE_LIMIT: str = os.environ.get("RATE_LIMIT", "100 per minute")
    RATELIMIT_STORAGE_URL: str = "memory://"

    # --- CORS ---
    ALLOWED_ORIGINS: list = [
        o.strip()
        for o in os.environ.get(
            "ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:5000"
        ).split(",")
        if o.strip()
    ]

    # --- ML Paths ---
    MODEL_DIR: str = os.environ.get("MODEL_DIR", "models/")

    # --- Logging ---
    LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.environ.get("LOG_FILE", "logs/app.log")

    # --- Testing ---
    TESTING: bool = False


class DevelopmentConfig(Config):
    """Development-specific configuration. Debug mode on, verbose logging."""

    DEBUG: bool = True
    LOG_LEVEL: str = "DEBUG"


class ProductionConfig(Config):
    """Production configuration. Debug off, strict CORS, external rate limit store."""

    DEBUG: bool = False
    LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "WARNING")

    # In production, prefer Redis for rate limiting state
    RATELIMIT_STORAGE_URL: str = os.environ.get("REDIS_URL", "memory://")


class TestingConfig(Config):
    """Testing configuration. In-memory DB, no rate limiting."""

    TESTING: bool = True
    DEBUG: bool = True
    MONGO_URI: str = ""           # No real DB in tests
    RATE_LIMIT: str = "10000 per minute"    # Effectively disabled


# Registry used by create_app()
config_map: dict = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
    "default": DevelopmentConfig,
}
