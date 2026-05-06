"""
tests/conftest.py
-----------------
pytest fixtures shared across all test modules.
"""

import pytest
from app import create_app


@pytest.fixture(scope="session")
def app():
    """Create a testing Flask app instance with mocked DB."""
    flask_app = create_app("testing")
    flask_app.config["TESTING"] = True
    flask_app.config["MONGO_URI"] = ""  # No real DB in tests
    yield flask_app


@pytest.fixture(scope="session")
def client(app):
    """Flask test client."""
    return app.test_client()


@pytest.fixture
def valid_predict_payload():
    """A valid prediction request payload."""
    return {
        "cgpa": 8.5,
        "iq": 115,
        "internships": 2,
        "communication_skill": 7,
        "dsa_score": 75,
        "core_cs_score": 80,
        "projects_completed": 3,
        "hackathons_won": 1,
        "aptitude_score": 78,
        "session_id": "test-session-001",
    }
