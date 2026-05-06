"""
tests/test_analytics.py
------------------------
Unit tests for analytics and health endpoints.
"""

import pytest


class TestHealthEndpoint:
    """Tests for GET /api/v1/health."""

    def test_health_returns_200(self, client):
        """Health check must always return 200."""
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200

    def test_health_structure(self, client):
        """Health response must include db and model_loaded fields."""
        resp = client.get("/api/v1/health")
        data = resp.get_json()
        assert "status" in data
        result = data.get("data", {})
        assert "model_loaded" in result
        assert "database" in result
        assert "connected" in result["database"]

    def test_health_offline_mode(self, client):
        """In testing config (no MONGO_URI), DB connected should be False."""
        resp = client.get("/api/v1/health")
        data = resp.get_json()
        db_status = data.get("data", {}).get("database", {})
        assert db_status.get("connected") is False


class TestAnalyticsEndpoints:
    """Tests for analytics summary and model info."""

    def test_summary_returns_200(self, client):
        """Summary endpoint must return 200."""
        resp = client.get("/api/v1/analytics/summary")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "success"

    def test_summary_structure(self, client):
        """Summary response must include expected keys."""
        resp = client.get("/api/v1/analytics/summary")
        result = resp.get_json().get("data", {})
        for key in ("total_predictions", "placed_count", "placement_rate"):
            assert key in result, f"Missing key: {key}"

    def test_model_info_returns_200(self, client):
        """Model info endpoint must return 200."""
        resp = client.get("/api/v1/analytics/model")
        assert resp.status_code == 200

    def test_model_info_structure(self, client):
        """Model info must include best_model key."""
        resp = client.get("/api/v1/analytics/model")
        result = resp.get_json().get("data", {})
        assert "best_model" in result

    def test_leaderboard_returns_200(self, client):
        """Leaderboard must return 200 even with empty DB."""
        resp = client.get("/api/v1/leaderboard")
        assert resp.status_code == 200
        data = resp.get_json()
        assert isinstance(data.get("data"), list)


class TestHistoryEndpoint:
    """Tests for GET /api/v1/history/<session_id>."""

    def test_history_no_db_returns_503(self, client):
        """Without DB, history returns 503."""
        resp = client.get("/api/v1/history/test-session-123")
        assert resp.status_code == 503

    def test_feedback_no_db_accepted(self, client):
        """Feedback without DB should be accepted gracefully."""
        payload = {
            "session_id": "test-session-123",
            "rating": 4,
            "was_accurate": True,
        }
        import json
        resp = client.post(
            "/api/v1/feedback",
            data=json.dumps(payload),
            content_type="application/json",
        )
        assert resp.status_code == 201

    def test_feedback_invalid_rating(self, client):
        """Rating outside 1-5 should return 400."""
        payload = {"session_id": "test", "rating": 6, "was_accurate": True}
        import json
        resp = client.post(
            "/api/v1/feedback",
            data=json.dumps(payload),
            content_type="application/json",
        )
        assert resp.status_code == 400
