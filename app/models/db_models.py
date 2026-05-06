"""
app/models/db_models.py
-----------------------
Dataclass-based MongoDB document shapes.
These are used as typed constructors when inserting documents into Atlas.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional


def _now() -> datetime:
    return datetime.utcnow()


@dataclass
class PredictionDocument:
    """Represents one row in the `predictions` collection."""

    session_id: str
    placed: bool
    probability: float
    user_metrics: Dict[str, Any]
    baseline_metrics: Dict[str, Any]
    actionable_feedback: List[str]
    recommended_roles: List[Dict[str, Any]]
    company_tiers: List[Dict[str, Any]]
    model_name: str
    timestamp: datetime = field(default_factory=_now)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a plain dict suitable for MongoDB insertion."""
        return asdict(self)


@dataclass
class ResumeDocument:
    """Represents one row in the `resumes` collection."""

    session_id: str
    file_hash: str
    filename: str
    parsed_fields: Dict[str, Any]
    raw_text: str
    timestamp: datetime = field(default_factory=_now)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UserDocument:
    """Represents one row in the `users` collection."""

    name: str
    email: str
    password_hash: str
    created_at: datetime = field(default_factory=_now)
    is_active: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FeedbackDocument:
    """Represents one row in the `feedback` collection."""

    session_id: str
    prediction_id: Optional[str]
    rating: int
    was_accurate: bool
    comment: Optional[str]
    timestamp: datetime = field(default_factory=_now)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelLogDocument:
    """Represents one row in the `model_logs` collection."""

    event: str
    best_model: str
    metrics: Dict[str, Any]
    timestamp: datetime = field(default_factory=_now)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
