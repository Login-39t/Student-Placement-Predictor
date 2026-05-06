"""
app/models/schemas.py
---------------------
Pydantic v2 request/response schemas for input validation.
All API route handlers validate incoming JSON against these models.
"""

from typing import Optional
from pydantic import BaseModel, Field, EmailStr, field_validator


class PredictRequest(BaseModel):
    """Schema for POST /api/v1/predict request body."""

    cgpa: float = Field(..., ge=4.0, le=10.0, description="CGPA on a 10-point scale")
    iq: float = Field(..., ge=70.0, le=160.0, description="IQ score")
    internships: int = Field(..., ge=0, le=10, description="Number of internships completed")
    communication_skill: int = Field(..., ge=1, le=10, description="Self-rated communication (1–10)")
    dsa_score: float = Field(..., ge=0.0, le=100.0, description="Data Structures & Algorithms score")
    core_cs_score: float = Field(..., ge=0.0, le=100.0, description="Core CS (OS/DBMS/Networks) score")
    projects_completed: int = Field(..., ge=0, le=20, description="Number of technical projects")
    hackathons_won: int = Field(..., ge=0, le=20, description="Hackathons won")
    aptitude_score: float = Field(..., ge=0.0, le=100.0, description="Aptitude / reasoning test score")
    session_id: Optional[str] = Field(None, description="Client-generated UUID session identifier")

    @field_validator("cgpa")
    @classmethod
    def cgpa_precision(cls, v: float) -> float:
        """Round CGPA to 2 decimal places."""
        return round(v, 2)


class FeedbackRequest(BaseModel):
    """Schema for POST /api/v1/feedback request body."""

    session_id: str = Field(..., min_length=1, description="Session UUID")
    prediction_id: Optional[str] = Field(None, description="MongoDB ObjectId of the prediction")
    rating: int = Field(..., ge=1, le=5, description="Star rating 1–5")
    was_accurate: bool = Field(..., description="Was the prediction accurate?")
    comment: Optional[str] = Field(None, max_length=500, description="Optional user comment")


class RegisterRequest(BaseModel):
    """Schema for POST /api/v1/auth/register."""

    name: str = Field(..., min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("password")
    @classmethod
    def password_strength(cls, v: str) -> str:
        """Enforce basic password complexity."""
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter.")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one digit.")
        return v


class LoginRequest(BaseModel):
    """Schema for POST /api/v1/auth/login."""

    email: EmailStr
    password: str = Field(..., min_length=1)
