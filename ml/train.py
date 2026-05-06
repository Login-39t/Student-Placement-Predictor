"""
ml/train.py
-----------
Full enterprise ML training pipeline.

Usage:
    python ml/train.py          # Full run with Optuna tuning
    python ml/train.py --fast   # Skip Optuna, use fixed hyperparameters
"""

import argparse
import json
import logging
import os
import sys
import warnings
from datetime import datetime
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ml.data_generator import generate_dataset
from ml.feature_engineering import (
    FEATURE_COLS,
    TARGET_COL,
    build_pipeline,
    get_features,
    save_pipeline,
)

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CAT_AVAILABLE = True
except ImportError:
    CAT_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = os.environ.get("MODEL_DIR", "models/")
N_SPLITS = 5
OPTUNA_TRIALS = 30
RANDOM_STATE = 42


# ------------------------------------------------------------------ #
#  Helper: evaluate a fitted model on a held-out test set
# ------------------------------------------------------------------ #
def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """
    Compute classification metrics for a trained model.

    Args:
        model:  A fitted sklearn-compatible classifier.
        X_test: Test features (scaled).
        y_test: Test labels.

    Returns:
        Dict with accuracy, precision, recall, f1, roc_auc, log_loss.
    """
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else np.zeros(len(y_test))
    )
    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "log_loss": round(log_loss(y_test, y_prob.clip(1e-9, 1-1e-9)), 4),
    }


# ------------------------------------------------------------------ #
#  Cross-validation scoring
# ------------------------------------------------------------------ #
def cv_score(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
) -> Dict[str, float]:
    """
    Run 5-fold StratifiedKFold cross-validation and return mean metrics.

    Args:
        model: An unfitted sklearn-compatible classifier.
        X:     Feature array (scaled).
        y:     Labels.

    Returns:
        Dict with mean cv_roc_auc and cv_f1.
    """
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        model,
        X,
        y,
        cv=skf,
        scoring=["roc_auc", "f1"],
        n_jobs=-1,
        error_score="raise",
    )
    return {
        "cv_roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
        "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
        "cv_f1_mean": round(float(scores["test_f1"].mean()), 4),
        "cv_f1_std": round(float(scores["test_f1"].std()), 4),
    }


# ------------------------------------------------------------------ #
#  Optuna objective builders
# ------------------------------------------------------------------ #
def _rf_objective(trial: Any, X: np.ndarray, y: np.ndarray) -> float:
    params = {
        "n_estimators": trial.suggest_categorical("n_estimators", [100, 300, 500]),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
    }
    model = RandomForestClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(model, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
    return float(scores["test_score"].mean())


def _xgb_objective(trial: Any, X: np.ndarray, y: np.ndarray) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    }
    model = XGBClassifier(**params, random_state=RANDOM_STATE, eval_metric="logloss", verbosity=0)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(model, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
    return float(scores["test_score"].mean())


def _lgb_objective(trial: Any, X: np.ndarray, y: np.ndarray) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 20, 150),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
    }
    model = LGBMClassifier(**params, random_state=RANDOM_STATE, verbosity=-1)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(model, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
    return float(scores["test_score"].mean())


# ------------------------------------------------------------------ #
#  Model catalogue
# ------------------------------------------------------------------ #
def get_base_models(fast: bool = False) -> Dict[str, Any]:
    """
    Return a dict of model_name -> fitted-or-unfitted estimators.

    Args:
        fast: If True, skip Optuna and use sensible defaults.

    Returns:
        Dict mapping model names to sklearn-compatible estimators.
    """
    models: Dict[str, Any] = {
        "Logistic_Regression_L2": LogisticRegression(
            C=1.0, penalty="l2", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Logistic_Regression_L1": LogisticRegression(
            C=1.0, penalty="l1", solver="liblinear", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Decision_Tree": DecisionTreeClassifier(
            max_depth=8, random_state=RANDOM_STATE
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient_Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=5, random_state=RANDOM_STATE
        ),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=200, learning_rate=0.5, random_state=RANDOM_STATE
        ),
        "SVM": SVC(
            kernel="rbf", probability=True, C=1.0, random_state=RANDOM_STATE
        ),
        "KNN_k5": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "KNN_k7": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
        "KNN_k11": KNeighborsClassifier(n_neighbors=11, n_jobs=-1),
        "MLP_Neural_Network": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            max_iter=300,
            random_state=RANDOM_STATE,
        ),
    }
    if XGB_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, eval_metric="logloss", verbosity=0,
        )
    if LGB_AVAILABLE:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=63,
            random_state=RANDOM_STATE, verbosity=-1,
        )
    if CAT_AVAILABLE:
        models["CatBoost"] = CatBoostClassifier(
            iterations=300, learning_rate=0.05, depth=6,
            random_seed=RANDOM_STATE, verbose=False,
        )
    return models


# ------------------------------------------------------------------ #
#  Optuna tuning dispatcher
# ------------------------------------------------------------------ #
def tune_model(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    n_trials: int = OPTUNA_TRIALS,
) -> Any:
    """
    Tune a named model with Optuna and return the best estimator.

    Args:
        name:     Model name key from get_base_models().
        X:        Training features.
        y:        Training labels.
        n_trials: Number of Optuna trials.

    Returns:
        A configured (unfitted) sklearn estimator with best hyperparameters.
    """
    if not OPTUNA_AVAILABLE:
        return None

    study = optuna.create_study(direction="maximize")

    if name == "Random_Forest":
        study.optimize(lambda t: _rf_objective(t, X, y), n_trials=n_trials, show_progress_bar=False)
        p = study.best_params
        return RandomForestClassifier(**p, random_state=RANDOM_STATE, n_jobs=-1)

    if name == "XGBoost" and XGB_AVAILABLE:
        study.optimize(lambda t: _xgb_objective(t, X, y), n_trials=n_trials, show_progress_bar=False)
        p = study.best_params
        return XGBClassifier(**p, random_state=RANDOM_STATE, eval_metric="logloss", verbosity=0)

    if name == "LightGBM" and LGB_AVAILABLE:
        study.optimize(lambda t: _lgb_objective(t, X, y), n_trials=n_trials, show_progress_bar=False)
        p = study.best_params
        return LGBMClassifier(**p, random_state=RANDOM_STATE, verbosity=-1)

    return None


# ------------------------------------------------------------------ #
#  Ensemble builders
# ------------------------------------------------------------------ #
def build_stacking_ensemble(top_models: List[Tuple[str, Any]]) -> StackingClassifier:
    """
    Build a stacking ensemble from the top 3 base models.

    Args:
        top_models: List of (name, estimator) tuples, at least 3 entries.

    Returns:
        An unfitted StackingClassifier with LR as meta-learner.
    """
    estimators = [(n, m) for n, m in top_models[:3]]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=500, random_state=RANDOM_STATE),
        cv=5,
        n_jobs=-1,
    )


def build_voting_ensemble(top_models: List[Tuple[str, Any]]) -> VotingClassifier:
    """
    Build a soft-voting ensemble from the top 5 base models.

    Args:
        top_models: List of (name, estimator) tuples, at least 5 entries.

    Returns:
        An unfitted VotingClassifier (soft voting).
    """
    estimators = [(n, m) for n, m in top_models[:5]]
    return VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)


# ------------------------------------------------------------------ #
#  SHAP analysis
# ------------------------------------------------------------------ #
def run_shap(model: Any, X_test: np.ndarray, model_name: str) -> None:
    """
    Compute SHAP values and save a summary bar plot.

    Args:
        model:      Fitted model to explain.
        X_test:     Test feature array.
        model_name: Used in the output filename.
    """
    try:
        import shap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        explainer = shap.Explainer(model, X_test, feature_names=FEATURE_COLS)
        shap_values = explainer(X_test[:500])

        plt.figure(figsize=(10, 6))
        shap.plots.bar(shap_values, max_display=9, show=False)
        plt.title(f"SHAP Feature Importance — {model_name}")
        plt.tight_layout()
        out_path = os.path.join(MODEL_DIR, "shap_importance.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        logger.info("SHAP plot saved -> %s", out_path)
    except Exception as exc:
        logger.warning("SHAP analysis skipped: %s", exc)


# ------------------------------------------------------------------ #
#  Baseline metrics for feedback generation
# ------------------------------------------------------------------ #
def save_baseline_metrics(df: pd.DataFrame) -> None:
    """Compute and save mean feature values of placed students."""
    placed = df[df[TARGET_COL] == 1]
    baseline = {col: round(float(placed[col].mean()), 2) for col in FEATURE_COLS}
    path = os.path.join(MODEL_DIR, "baseline_metrics.json")
    with open(path, "w") as fh:
        json.dump(baseline, fh, indent=2)
    logger.info("Baseline metrics saved -> %s", path)


# ------------------------------------------------------------------ #
#  Main training pipeline
# ------------------------------------------------------------------ #
def main(fast: bool = False) -> None:
    """
    Orchestrate the full training pipeline.

    Args:
        fast: If True, skip Optuna tuning (much faster, ~2 min total).
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # 1. Generate data
    logger.info("Generating synthetic dataset (10,000 samples)...")
    df = generate_dataset(n_samples=10000, seed=RANDOM_STATE)
    save_baseline_metrics(df)

    X_raw = get_features(df).values
    y = df[TARGET_COL].values

    # 2. Scale features
    logger.info("Fitting StandardScaler...")
    pipeline = build_pipeline()
    X_scaled = pipeline.fit_transform(X_raw)
    save_pipeline(pipeline, os.path.join(MODEL_DIR, "scaler.joblib"))

    # 3. SMOTE oversampling on training split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    logger.info(
        "After SMOTE: %d samples (was %d)",
        len(X_train_sm), len(X_train)
    )

    # 4. Train all base models
    base_models = get_base_models(fast=fast)
    comparison: Dict[str, Any] = {}
    trained: Dict[str, Any] = {}

    for name, model in base_models.items():
        logger.info("Training %s...", name)

        # Optuna tuning for key models
        if not fast and OPTUNA_AVAILABLE and name in ("Random_Forest", "XGBoost", "LightGBM"):
            logger.info("  Running Optuna tuning (%d trials)...", OPTUNA_TRIALS)
            tuned = tune_model(name, X_train_sm, y_train_sm, n_trials=OPTUNA_TRIALS)
            if tuned is not None:
                model = tuned

        model.fit(X_train_sm, y_train_sm)
        metrics = evaluate_model(model, X_test, y_test)
        cv_metrics = cv_score(model, X_scaled, y)

        record = {**metrics, **cv_metrics, "trained_at": datetime.utcnow().isoformat()}
        comparison[name] = record
        trained[name] = model

        # Save individual model
        joblib.dump(model, os.path.join(MODEL_DIR, f"{name}.joblib"))
        logger.info(
            "  %s -> ROC-AUC: %.4f | CV-AUC: %.4f +/- %.4f",
            name, metrics["roc_auc"], cv_metrics["cv_roc_auc_mean"], cv_metrics["cv_roc_auc_std"]
        )

    # 5. Build ensembles from top 5 base models by CV AUC
    ranked = sorted(trained.items(), key=lambda kv: comparison[kv[0]]["cv_roc_auc_mean"], reverse=True)

    if len(ranked) >= 3:
        logger.info("Building Stacking Ensemble...")
        stacking = build_stacking_ensemble(ranked)
        stacking.fit(X_train_sm, y_train_sm)
        sm_metrics = evaluate_model(stacking, X_test, y_test)
        sm_cv = cv_score(stacking, X_scaled, y)
        comparison["Stacking_Ensemble"] = {**sm_metrics, **sm_cv, "trained_at": datetime.utcnow().isoformat()}
        trained["Stacking_Ensemble"] = stacking
        joblib.dump(stacking, os.path.join(MODEL_DIR, "Stacking_Ensemble.joblib"))
        ranked.append(("Stacking_Ensemble", stacking))

    if len(ranked) >= 5:
        logger.info("Building Voting Ensemble...")
        # rebuild ranked after adding stacking
        ranked_all = sorted(
            [(n, m) for n, m in trained.items()],
            key=lambda kv: comparison[kv[0]]["cv_roc_auc_mean"],
            reverse=True,
        )
        voting = build_voting_ensemble(ranked_all)
        voting.fit(X_train_sm, y_train_sm)
        vt_metrics = evaluate_model(voting, X_test, y_test)
        vt_cv = cv_score(voting, X_scaled, y)
        comparison["Voting_Ensemble"] = {**vt_metrics, **vt_cv, "trained_at": datetime.utcnow().isoformat()}
        trained["Voting_Ensemble"] = voting
        joblib.dump(voting, os.path.join(MODEL_DIR, "Voting_Ensemble.joblib"))

    # 6. Select best model by CV ROC-AUC
    best_name = max(comparison, key=lambda k: comparison[k]["cv_roc_auc_mean"])
    best_model = trained[best_name]
    joblib.dump(best_model, os.path.join(MODEL_DIR, "Best_Model.joblib"))
    logger.info("Best model: %s (CV AUC=%.4f)", best_name, comparison[best_name]["cv_roc_auc_mean"])

    # 7. Save comparison JSON
    comparison_out = {
        "best_model": best_name,
        "generated_at": datetime.utcnow().isoformat(),
        "models": comparison,
    }
    with open(os.path.join(MODEL_DIR, "model_comparison.json"), "w") as fh:
        json.dump(comparison_out, fh, indent=2)
    logger.info("model_comparison.json saved.")

    # 8. SHAP on best model
    logger.info("Running SHAP analysis on best model...")
    run_shap(best_model, X_test, best_name)

    logger.info("Training pipeline complete.")
    logger.info("=" * 55)
    logger.info("%-30s %8s %8s", "Model", "AUC", "F1")
    logger.info("-" * 55)
    for name, rec in sorted(comparison.items(), key=lambda kv: kv[1]["cv_roc_auc_mean"], reverse=True):
        logger.info("%-30s %8.4f %8.4f", name, rec["cv_roc_auc_mean"], rec["cv_f1_mean"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train placement predictor models.")
    parser.add_argument("--fast", action="store_true", help="Skip Optuna tuning for a quick run.")
    args = parser.parse_args()
    main(fast=args.fast)
