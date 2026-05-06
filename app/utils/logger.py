"""
app/utils/logger.py
-------------------
Structured logging setup. Writes to both console and a rotating log file.
"""

import logging
import os
from logging.handlers import RotatingFileHandler

from flask import Flask


def setup_logger(app: Flask) -> None:
    """
    Configure rotating file + stream handlers on the Flask app logger.

    Args:
        app: The Flask application instance.
    """
    log_level_str: str = app.config.get("LOG_LEVEL", "INFO")
    log_file: str = app.config.get("LOG_FILE", "logs/app.log")
    log_level: int = getattr(logging, log_level_str.upper(), logging.INFO)

    # Ensure log directory exists
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # Rotating file handler (10 MB per file, keep 5 backups)
    file_handler = RotatingFileHandler(log_file, maxBytes=10 * 1024 * 1024, backupCount=5)
    file_handler.setLevel(log_level)
    file_handler.setFormatter(fmt)

    # Stream handler
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(log_level)
    stream_handler.setFormatter(fmt)

    app.logger.setLevel(log_level)
    app.logger.addHandler(file_handler)
    app.logger.addHandler(stream_handler)

    # Also configure the root logger so third-party libs use the same format
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    if not root_logger.handlers:
        root_logger.addHandler(stream_handler)
