"""
ml/feature_engineering.py
--------------------------
Feature preprocessing pipeline for the placement predictor.

Defines the feature columns, builds a StandardScaler pipeline,
and provides helpers to fit/transform data and save/load the scaler.

Usage:
    from ml.feature_engineering import build_pipeline, FEATURE_COLS

    pipeline = build_pipeline()
    X_train_scaled = pipeline.fit_transform(X_train)
    X_test_scaled  = pipeline.transform(X_test)
    save_pipeline(pipeline, "models/scaler.joblib")
"""

import os
from typing import List

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------ #
#  Feature column order — must match app inference order exactly
# ------------------------------------------------------------------ #
FEATURE_COLS: List[str] = [
    "cgpa",
    "iq",
    "internships",
    "communication_skill",
    "dsa_score",
    "core_cs_score",
    "projects_completed",
    "hackathons_won",
    "aptitude_score",
]

TARGET_COL: str = "placed"


def build_pipeline() -> Pipeline:
    """
    Build a scikit-learn Pipeline with StandardScaler.

    Returns:
        An unfitted sklearn Pipeline ready for fit_transform().
    """
    return Pipeline(steps=[("scaler", StandardScaler())])


def get_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract feature columns from a DataFrame in the canonical order.

    Args:
        df: Source DataFrame containing at least FEATURE_COLS.

    Returns:
        A DataFrame with only FEATURE_COLS, in order.
    """
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")
    return df[FEATURE_COLS].copy()


def save_pipeline(pipeline: Pipeline, path: str) -> None:
    """
    Persist a fitted pipeline to disk with joblib.

    Args:
        pipeline: A fitted sklearn Pipeline.
        path:     Destination file path (e.g., 'models/scaler.joblib').
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipeline, path)
    print(f"[feature_engineering] Saved pipeline -> {path}")


def load_pipeline(path: str) -> Pipeline:
    """
    Load a fitted pipeline from disk.

    Args:
        path: Path to a .joblib file saved by save_pipeline().

    Returns:
        The loaded sklearn Pipeline.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Pipeline not found at: {path}")
    return joblib.load(path)


def prepare_input(data: dict) -> np.ndarray:
    """
    Convert a raw prediction request dict into a scaled numpy array.

    Loads the scaler from MODEL_DIR/scaler.joblib automatically.

    Args:
        data: Dict with keys matching FEATURE_COLS.

    Returns:
        A 2-D numpy array of shape (1, len(FEATURE_COLS)), scaled.
    """
    model_dir = os.environ.get("MODEL_DIR", "models/")
    scaler_path = os.path.join(model_dir, "scaler.joblib")
    pipeline = load_pipeline(scaler_path)

    row = [[float(data.get(col, 0)) for col in FEATURE_COLS]]
    df_input = pd.DataFrame(row, columns=FEATURE_COLS)
    return pipeline.transform(df_input)
