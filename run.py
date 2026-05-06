"""
run.py
------
Application entry point. Run with:
  python run.py                    # Development server
  gunicorn "run:app" -w 4          # Production (gunicorn)
"""

import os
from app import create_app

config_name: str = os.environ.get("FLASK_ENV", "development")
app = create_app(config_name)

if __name__ == "__main__":
    port: int = int(os.environ.get("PORT", 5000))
    debug: bool = config_name == "development"
    app.run(host="0.0.0.0", port=port, debug=debug)
