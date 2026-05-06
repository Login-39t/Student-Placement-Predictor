"""
app/__init__.py
---------------
Application factory. Creates and configures the Flask app instance.

Usage:
    from app import create_app
    app = create_app("development")
"""

import logging
import os

from flask import Flask, jsonify

from config import config_map


def create_app(config_name: str = "development") -> Flask:
    """
    Flask application factory.

    Args:
        config_name: One of 'development', 'production', 'testing'.

    Returns:
        A configured Flask application instance.
    """
    app = Flask(
        __name__,
        template_folder=os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates"),
        static_folder=os.path.join(os.path.dirname(os.path.dirname(__file__)), "static"),
    )

    # Load config
    cfg = config_map.get(config_name, config_map["default"])
    app.config.from_object(cfg)

    # ------------------------------------------------------------------ #
    #  Set up structured logging
    # ------------------------------------------------------------------ #
    from app.utils.logger import setup_logger
    setup_logger(app)

    # ------------------------------------------------------------------ #
    #  Initialize extensions (DB, limiter, CORS)
    # ------------------------------------------------------------------ #
    from app.extensions import init_extensions
    init_extensions(app)

    # ------------------------------------------------------------------ #
    #  Register blueprints under /api/v1/
    # ------------------------------------------------------------------ #
    from app.api.v1.predict import predict_bp
    from app.api.v1.analytics import analytics_bp
    from app.api.v1.auth import auth_bp
    from app.api.v1.history import history_bp

    app.register_blueprint(predict_bp,   url_prefix="/api/v1")
    app.register_blueprint(analytics_bp, url_prefix="/api/v1")
    app.register_blueprint(auth_bp,      url_prefix="/api/v1/auth")
    app.register_blueprint(history_bp,   url_prefix="/api/v1")

    # ------------------------------------------------------------------ #
    #  Serve frontend
    # ------------------------------------------------------------------ #
    from flask import render_template

    @app.route("/")
    def index():
        """Serve the main SPA page."""
        return render_template("index.html")

    # ------------------------------------------------------------------ #
    #  Global JSON error handlers
    # ------------------------------------------------------------------ #
    from app.utils.response import error_response

    @app.errorhandler(400)
    def bad_request(e):
        return error_response("Bad request", 400)

    @app.errorhandler(401)
    def unauthorized(e):
        return error_response("Unauthorized", 401)

    @app.errorhandler(403)
    def forbidden(e):
        return error_response("Forbidden", 403)

    @app.errorhandler(404)
    def not_found(e):
        return error_response("Resource not found", 404)

    @app.errorhandler(405)
    def method_not_allowed(e):
        return error_response("Method not allowed", 405)

    @app.errorhandler(429)
    def rate_limited(e):
        return error_response("Rate limit exceeded. Try again later.", 429)

    @app.errorhandler(500)
    def internal_error(e):
        app.logger.error("Internal server error: %s", str(e))
        return error_response("Internal server error", 500)

    # ------------------------------------------------------------------ #
    #  Startup: verify MongoDB + log model version
    # ------------------------------------------------------------------ #
    with app.app_context():
        _startup_checks(app)

    return app


def _startup_checks(app: Flask) -> None:
    """
    Run startup checks: verify DB connection and log loaded model version.

    Args:
        app: The Flask application instance.
    """
    from app.extensions import get_db
    from app.services.analytics_service import get_model_info

    logger = logging.getLogger(__name__)

    # MongoDB ping
    try:
        db = get_db()
        if db is not None:
            db.client.admin.command("ping")
            logger.info("MongoDB connection verified.")
        else:
            logger.warning("MongoDB not configured — running in offline mode.")
    except Exception as exc:
        logger.warning("MongoDB unreachable: %s — running in offline mode.", exc)

    # Log model version to DB
    try:
        info = get_model_info()
        best = info.get("best_model", "unknown")
        logger.info("Best model loaded: %s", best)

        db = get_db()
        if db is not None:
            db["model_logs"].insert_one({
                "event": "startup",
                "best_model": best,
                "metrics": info.get("models", {}).get(best, {}),
                "timestamp": __import__("datetime").datetime.utcnow(),
            })
    except Exception as exc:
        logger.warning("Could not log model version: %s", exc)
