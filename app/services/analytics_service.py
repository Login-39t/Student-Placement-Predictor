"""
app/services/analytics_service.py
----------------------------------
MongoDB aggregation queries and model info retrieval for analytics endpoints.
All functions degrade gracefully when no DB connection is available.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

from app.extensions import get_db

logger = logging.getLogger(__name__)
MODEL_DIR: str = os.environ.get("MODEL_DIR", "models/")


def get_summary() -> Dict[str, Any]:
    """
    Aggregate placement statistics from the predictions collection.

    Returns:
        Dict with total_predictions, placed_count, not_placed_count,
        placement_rate, avg_scores per feature, and role_distribution.
        Falls back to empty/zero values if DB is unavailable.
    """
    db = get_db()
    if db is None:
        return _empty_summary()

    try:
        total = db["predictions"].count_documents({})
        placed = db["predictions"].count_documents({"placed": True})
        not_placed = total - placed

        placement_rate = round((placed / total * 100), 1) if total > 0 else 0.0

        # Average user metrics across all predictions
        pipeline = [
            {
                "$group": {
                    "_id": None,
                    "avg_cgpa":              {"$avg": "$user_metrics.cgpa"},
                    "avg_dsa_score":         {"$avg": "$user_metrics.dsa_score"},
                    "avg_core_cs_score":     {"$avg": "$user_metrics.core_cs_score"},
                    "avg_aptitude_score":    {"$avg": "$user_metrics.aptitude_score"},
                    "avg_projects":          {"$avg": "$user_metrics.projects_completed"},
                    "avg_internships":       {"$avg": "$user_metrics.internships"},
                    "avg_communication":     {"$avg": "$user_metrics.communication_skill"},
                }
            }
        ]
        agg_result = list(db["predictions"].aggregate(pipeline))
        avg_scores: Dict[str, float] = {}
        if agg_result:
            raw = agg_result[0]
            avg_scores = {
                k.replace("avg_", ""): round(float(v or 0), 2)
                for k, v in raw.items()
                if k != "_id"
            }

        # Role distribution from recommended_roles
        role_pipeline = [
            {"$unwind": "$recommended_roles"},
            {"$match":  {"recommended_roles.match_score": {"$gt": 0}}},
            {
                "$group": {
                    "_id":   "$recommended_roles.role",
                    "count": {"$sum": 1},
                }
            },
            {"$sort": {"count": -1}},
            {"$limit": 10},
        ]
        roles_raw = list(db["predictions"].aggregate(role_pipeline))
        role_distribution = [{"role": r["_id"], "count": r["count"]} for r in roles_raw]

        return {
            "total_predictions": total,
            "placed_count": placed,
            "not_placed_count": not_placed,
            "placement_rate": placement_rate,
            "avg_scores": avg_scores,
            "role_distribution": role_distribution,
        }

    except Exception as exc:
        logger.warning("Analytics summary aggregation failed: %s", exc)
        return _empty_summary()


def get_model_info() -> Dict[str, Any]:
    """
    Read and return the model_comparison.json content.

    Returns:
        Dict with best_model, generated_at, and per-model metrics.
        Returns empty dict if file not found.
    """
    path = os.path.join(MODEL_DIR, "model_comparison.json")
    if not os.path.exists(path):
        logger.warning("model_comparison.json not found at '%s'.", path)
        return {"best_model": "not_trained", "models": {}}

    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception as exc:
        logger.error("Failed to read model_comparison.json: %s", exc)
        return {"best_model": "error", "models": {}}


def get_leaderboard() -> List[Dict[str, Any]]:
    """
    Fetch the top 10 highest-probability student profiles (anonymized).

    Returns:
        List of dicts with probability, placed flag, and anonymized metrics.
        Returns empty list if DB is unavailable.
    """
    db = get_db()
    if db is None:
        return []

    try:
        cursor = (
            db["predictions"]
            .find(
                {"placed": True},
                {
                    "_id": 0,
                    "probability": 1,
                    "user_metrics": 1,
                    "recommended_roles": 1,
                    "timestamp": 1,
                },
            )
            .sort("probability", -1)
            .limit(10)
        )
        results = []
        for i, doc in enumerate(cursor):
            metrics = doc.get("user_metrics", {})
            results.append({
                "rank": i + 1,
                "probability": doc.get("probability", 0),
                "cgpa": metrics.get("cgpa", 0),
                "dsa_score": metrics.get("dsa_score", 0),
                "core_cs_score": metrics.get("core_cs_score", 0),
                "projects_completed": metrics.get("projects_completed", 0),
                "top_role": (doc.get("recommended_roles") or [{}])[0].get("role", "N/A"),
            })
        return results

    except Exception as exc:
        logger.warning("Leaderboard query failed: %s", exc)
        return []


def get_db_status() -> Dict[str, Any]:
    """
    Perform a lightweight MongoDB ping to check connection status.

    Returns:
        Dict with 'connected' bool and optional error message.
    """
    db = get_db()
    if db is None:
        return {"connected": False, "reason": "MONGO_URI not configured"}
    try:
        db.client.admin.command("ping")
        return {"connected": True}
    except Exception as exc:
        return {"connected": False, "reason": str(exc)}


def _empty_summary() -> Dict[str, Any]:
    """Return a zero-value summary dict for offline mode."""
    return {
        "total_predictions": 0,
        "placed_count": 0,
        "not_placed_count": 0,
        "placement_rate": 0.0,
        "avg_scores": {},
        "role_distribution": [],
    }
