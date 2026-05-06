"""
tests/test_predict.py
---------------------
Unit tests for the /api/v1/predict endpoint.
"""

import json
import pytest


class TestPredictEndpoint:
    """Tests for POST /api/v1/predict."""

    def test_predict_valid_input(self, client, valid_predict_payload):
        """A well-formed request should return 200 or 503 (if model not trained)."""
        resp = client.post(
            "/api/v1/predict",
            data=json.dumps(valid_predict_payload),
            content_type="application/json",
        )
        assert resp.status_code in (200, 503)
        data = resp.get_json()
        assert "status" in data
        assert "timestamp" in data

    def test_predict_missing_body(self, client):
        """Empty body should return 400."""
        resp = client.post("/api/v1/predict", data="", content_type="application/json")
        assert resp.status_code == 400
        data = resp.get_json()
        assert data["status"] == "error"

    def test_predict_invalid_cgpa_too_low(self, client, valid_predict_payload):
        """CGPA below 4.0 should fail validation."""
        payload = {**valid_predict_payload, "cgpa": 1.0}
        resp = client.post(
            "/api/v1/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        assert resp.status_code == 400
        data = resp.get_json()
        assert data["status"] == "error"
        assert "Validation" in data["message"]

    def test_predict_invalid_cgpa_too_high(self, client, valid_predict_payload):
        """CGPA above 10.0 should fail validation."""
        payload = {**valid_predict_payload, "cgpa": 11.0}
        resp = client.post(
            "/api/v1/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        assert resp.status_code == 400

    def test_predict_invalid_rating(self, client, valid_predict_payload):
        """communication_skill > 10 should fail validation."""
        payload = {**valid_predict_payload, "communication_skill": 15}
        resp = client.post(
            "/api/v1/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        assert resp.status_code == 400

    def test_predict_response_structure(self, client, valid_predict_payload):
        """If model is loaded, response data must have required keys."""
        resp = client.post(
            "/api/v1/predict",
            data=json.dumps(valid_predict_payload),
            content_type="application/json",
        )
        if resp.status_code == 200:
            result = resp.get_json()["data"]
            assert "placed" in result
            assert "probability" in result
            assert "actionable_feedback" in result
            assert "recommended_roles" in result
            assert "company_tiers" in result

    def test_predict_wrong_content_type(self, client, valid_predict_payload):
        """Non-JSON content-type should return 400."""
        resp = client.post(
            "/api/v1/predict",
            data=json.dumps(valid_predict_payload),
            content_type="text/plain",
        )
        assert resp.status_code == 400
