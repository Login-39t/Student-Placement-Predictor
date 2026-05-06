"""
app/services/prediction_service.py
-----------------------------------
Core ML inference and business logic for placement predictions.
Loads Best_Model.joblib + scaler.joblib once at module level (lazy singleton).
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from ml.feature_engineering import FEATURE_COLS, load_pipeline

logger = logging.getLogger(__name__)

MODEL_DIR: str = os.environ.get("MODEL_DIR", "models/")

# Lazy singletons — loaded once on first call
_model: Optional[Any] = None
_pipeline: Optional[Any] = None
_baseline: Optional[Dict[str, float]] = None
_model_name: str = "unknown"


def _load_artifacts() -> Tuple[Any, Any, Dict[str, float], str]:
    """
    Load model, scaler pipeline, baseline metrics, and model name from disk.

    Returns:
        Tuple of (model, pipeline, baseline_dict, model_name_str).

    Raises:
        FileNotFoundError: If required model files are missing.
    """
    global _model, _pipeline, _baseline, _model_name

    if _model is None:
        model_path = os.path.join(MODEL_DIR, "Best_Model.joblib")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Best_Model.joblib not found at '{model_path}'. "
                "Run 'python ml/train.py --fast' first."
            )
        _model = joblib.load(model_path)
        logger.info("Best_Model.joblib loaded.")

    if _pipeline is None:
        scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(
                f"scaler.joblib not found at '{scaler_path}'. "
                "Run 'python ml/train.py --fast' first."
            )
        _pipeline = load_pipeline(scaler_path)
        logger.info("scaler.joblib loaded.")

    if _baseline is None:
        baseline_path = os.path.join(MODEL_DIR, "baseline_metrics.json")
        if os.path.exists(baseline_path):
            with open(baseline_path) as fh:
                _baseline = json.load(fh)
        else:
            _baseline = {}

    if _model_name == "unknown":
        comp_path = os.path.join(MODEL_DIR, "model_comparison.json")
        if os.path.exists(comp_path):
            with open(comp_path) as fh:
                data = json.load(fh)
            _model_name = data.get("best_model", "unknown")

    return _model, _pipeline, _baseline, _model_name


def run_inference(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run the full placement prediction pipeline for a single student profile.

    Args:
        data: Dict with keys matching FEATURE_COLS (values can be str or numeric).

    Returns:
        Full prediction result dict including probability, feedback, roles, tiers.

    Raises:
        FileNotFoundError: If model artifacts are not yet trained.
        ValueError:        If input data cannot be parsed.
    """
    model, pipeline, baseline, model_name = _load_artifacts()

    # Build input DataFrame
    user_features: Dict[str, float] = {
        "cgpa":               float(data.get("cgpa", 7.0)),
        "iq":                 float(data.get("iq", 100.0)),
        "internships":        int(data.get("internships", 0)),
        "communication_skill":int(data.get("communication_skill", 5)),
        "dsa_score":          float(data.get("dsa_score", 50.0)),
        "core_cs_score":      float(data.get("core_cs_score", 50.0)),
        "projects_completed": int(data.get("projects_completed", 0)),
        "hackathons_won":     int(data.get("hackathons_won", 0)),
        "aptitude_score":     float(data.get("aptitude_score", 50.0)),
    }

    df_input = pd.DataFrame([user_features], columns=FEATURE_COLS)
    X_scaled = pipeline.transform(df_input)

    prediction: int = int(model.predict(X_scaled)[0])
    probability: float = float(model.predict_proba(X_scaled)[0][1]) * 100

    feedback = generate_actionable_feedback(user_features, baseline)
    roles = recommend_roles(user_features)
    tiers = estimate_company_tier_fit(probability)

    return {
        "placed": bool(prediction),
        "probability": round(probability, 1),
        "prediction_text": (
            "Likely to be Placed" if prediction == 1 else "Needs Improvement for Placement"
        ),
        "user_metrics": user_features,
        "baseline_metrics": baseline,
        "actionable_feedback": feedback,
        "recommended_roles": roles,
        "company_tiers": tiers,
        "model_used": model_name,
    }


def generate_actionable_feedback(
    user_data: Dict[str, float],
    baseline: Dict[str, float],
) -> List[str]:
    """
    Compare user metrics to placed-student baselines and generate tips.

    Args:
        user_data: Feature dict for this student.
        baseline:  Mean feature values for placed students.

    Returns:
        List of actionable improvement strings.
    """
    if not baseline:
        return ["Train the model first to generate personalized feedback."]

    tips: List[str] = []

    if user_data["dsa_score"] < baseline.get("dsa_score", 70) - 5:
        diff = int(baseline["dsa_score"] - user_data["dsa_score"])
        tips.append(f"Improve your DSA score by ~{diff} points. Focus on LeetCode / CodeChef.")

    if user_data["core_cs_score"] < baseline.get("core_cs_score", 70) - 5:
        diff = int(baseline["core_cs_score"] - user_data["core_cs_score"])
        tips.append(f"Brush up on OS, DBMS, and Networks to gain ~{diff} points in Core CS.")

    if user_data["projects_completed"] < baseline.get("projects_completed", 3):
        diff = max(1, int(baseline["projects_completed"] - user_data["projects_completed"]))
        tips.append(f"Add {diff} more end-to-end project(s) to your portfolio.")

    if user_data["hackathons_won"] < baseline.get("hackathons_won", 1):
        tips.append("Participate in hackathons to demonstrate real-world problem solving.")

    if user_data["internships"] < baseline.get("internships", 1) and user_data["internships"] < 2:
        tips.append("Secure at least one more internship for practical industry experience.")

    if user_data["aptitude_score"] < baseline.get("aptitude_score", 70) - 10:
        tips.append("Practice quantitative and logical reasoning to boost your aptitude score.")

    if user_data["communication_skill"] < baseline.get("communication_skill", 7) - 1:
        tips.append("Work on soft skills and communication through mock interviews.")

    if not tips:
        tips.append("Your profile is strong across all major academic and technical metrics!")

    return tips


def recommend_roles(user_data: Dict[str, float]) -> List[Dict[str, Any]]:
    """
    Score the student's fit for four role archetypes.

    Args:
        user_data: Feature dict for this student.

    Returns:
        Top 3 roles as dicts with 'role' and 'match_score' (0–100).
    """
    scores: Dict[str, float] = {
        "Backend / SDE": (
            user_data["dsa_score"] * 0.4
            + user_data["core_cs_score"] * 0.4
            + user_data["projects_completed"] * 5
        ),
        "Data Scientist / ML": (
            user_data["aptitude_score"] * 0.3
            + user_data["dsa_score"] * 0.3
            + user_data["iq"] * 0.4
        ),
        "Cloud / DevOps": (
            user_data["core_cs_score"] * 0.5
            + user_data["projects_completed"] * 10
            + user_data["dsa_score"] * 0.1
        ),
        "Product Manager": (
            user_data["communication_skill"] * 10
            + user_data["aptitude_score"] * 0.2
            + user_data["projects_completed"] * 5
        ),
    }
    sorted_roles = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [
        {"role": role, "match_score": min(100, int((score / 150) * 100))}
        for role, score in sorted_roles[:3]
    ]


def estimate_company_tier_fit(probability: float) -> List[Dict[str, Any]]:
    """
    Estimate fit for company tiers based on overall placement probability.

    Args:
        probability: Placement probability 0–100.

    Returns:
        List of tier dicts with 'tier' and 'chance' (0–100).
    """
    return [
        {"tier": "Tier 1 (FAANG / MAMAA)",     "chance": max(0, min(100, int((probability - 70) * 3)))},
        {"tier": "Tier 2 (Unicorns / Startups)","chance": max(0, min(100, int((probability - 40) * 2)))},
        {"tier": "Tier 3 (Service / IT)",       "chance": max(0, min(100, int(probability * 1.2)))},
    ]


def is_model_loaded() -> bool:
    """
    Check whether the Best_Model.joblib file exists on disk.

    Returns:
        True if the model file is present.
    """
    return os.path.exists(os.path.join(MODEL_DIR, "Best_Model.joblib"))
