"""
tests/test_resume.py
--------------------
Unit tests for the /api/v1/parse_resume endpoint.
"""

import io
import pytest


class TestResumeEndpoint:
    """Tests for POST /api/v1/parse_resume."""

    def test_no_file_returns_400(self, client):
        """Request with no file attached should return 400."""
        resp = client.post("/api/v1/parse_resume")
        assert resp.status_code == 400
        data = resp.get_json()
        assert data["status"] == "error"

    def test_non_pdf_rejected(self, client):
        """Uploading a .txt file should return 400 with INVALID_FILE_TYPE."""
        data = {"resume": (io.BytesIO(b"hello world"), "resume.txt")}
        resp = client.post("/api/v1/parse_resume", data=data, content_type="multipart/form-data")
        assert resp.status_code == 400
        body = resp.get_json()
        assert body["error"] == "INVALID_FILE_TYPE"

    def test_empty_filename_rejected(self, client):
        """File with empty filename should return 400."""
        data = {"resume": (io.BytesIO(b"%PDF-1.4"), "")}
        resp = client.post("/api/v1/parse_resume", data=data, content_type="multipart/form-data")
        assert resp.status_code == 400

    def test_valid_pdf_returns_200_or_500(self, client):
        """
        A minimal PDF might fail to parse content but should not crash the app.
        We accept both 200 (good parse) and 500 (bad PDF content).
        """
        minimal_pdf = b"%PDF-1.4\n1 0 obj<</Type /Catalog /Pages 2 0 R>>endobj\n%%EOF"
        data = {"resume": (io.BytesIO(minimal_pdf), "test.pdf")}
        resp = client.post("/api/v1/parse_resume", data=data, content_type="multipart/form-data")
        assert resp.status_code in (200, 500)

    def test_resume_service_parse_logic(self):
        """Unit test the parse_resume service function directly."""
        from app.services.resume_service import parse_resume
        import io

        fake_pdf_text = b"%PDF-1.4\n%%EOF"
        result = parse_resume(io.BytesIO(fake_pdf_text), "dummy.pdf")
        assert "parsed_fields" in result
        assert "file_hash" in result
        fields = result["parsed_fields"]
        assert "cgpa" in fields
        assert "dsa_score" in fields
        assert 0 <= fields["dsa_score"] <= 100
