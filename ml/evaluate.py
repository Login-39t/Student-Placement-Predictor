"""
ml/evaluate.py
--------------
Post-training evaluation: generates confusion matrices and ROC curves
for every saved model in the models/ directory.

Usage:
    python ml/evaluate.py
"""

import json
import logging
import os
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
    roc_curve,
    auc,
)

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ml.data_generator import generate_dataset
from ml.feature_engineering import FEATURE_COLS, TARGET_COL, load_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = os.environ.get("MODEL_DIR", "models/")
PLOTS_DIR = os.path.join(MODEL_DIR, "plots")


def load_test_data() -> tuple:
    """
    Regenerate data with the same seed and return a scaled test split.

    Returns:
        Tuple of (X_test, y_test) as numpy arrays.
    """
    from sklearn.model_selection import train_test_split

    df = generate_dataset(n_samples=10000, seed=42)
    X_raw = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")
    pipeline = load_pipeline(scaler_path)
    X_scaled = pipeline.transform(X_raw)

    _, X_test, _, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_test, y_test


def plot_confusion_matrix(model: object, X_test: np.ndarray, y_test: np.ndarray, name: str) -> None:
    """
    Save a styled confusion matrix PNG for a given model.

    Args:
        model:  Fitted classifier.
        X_test: Test features.
        y_test: True labels.
        name:   Model name (used for title and filename).
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Not Placed", "Placed"],
        yticklabels=["Not Placed", "Placed"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {name.replace('_', ' ')}", fontsize=13, pad=12)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, f"{name}_confusion_matrix.png")
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info("  Saved confusion matrix → %s", out)


def plot_roc_curve(model: object, X_test: np.ndarray, y_test: np.ndarray, name: str) -> None:
    """
    Save a ROC curve PNG for a given model.

    Args:
        model:  Fitted classifier.
        X_test: Test features.
        y_test: True labels.
        name:   Model name.
    """
    if not hasattr(model, "predict_proba"):
        logger.info("  %s has no predict_proba — skipping ROC curve.", name)
        return

    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="#5c6bc0", lw=2, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, linestyle="--", label="Random")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {name.replace('_', ' ')}", fontsize=13)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, f"{name}_roc_curve.png")
    plt.savefig(out, dpi=150)
    plt.close()
    logger.info("  Saved ROC curve → %s", out)


def print_comparison_table() -> None:
    """Load and pretty-print model_comparison.json to the console."""
    path = os.path.join(MODEL_DIR, "model_comparison.json")
    if not os.path.exists(path):
        logger.warning("model_comparison.json not found — run train.py first.")
        return

    with open(path) as fh:
        data = json.load(fh)

    models = data.get("models", {})
    best = data.get("best_model", "")
    print(f"\n{'='*72}")
    print(f"  MODEL COMPARISON TABLE   |  Best: {best}")
    print(f"{'='*72}")
    header = f"{'Model':<30} {'AUC':>7} {'F1':>7} {'Acc':>7} {'Prec':>7} {'Rec':>7}"
    print(header)
    print("-" * 72)
    for name, rec in sorted(models.items(), key=lambda kv: kv[1].get("cv_roc_auc_mean", 0), reverse=True):
        marker = " ★" if name == best else ""
        print(
            f"{name:<30} "
            f"{rec.get('cv_roc_auc_mean', 0):>7.4f} "
            f"{rec.get('cv_f1_mean', 0):>7.4f} "
            f"{rec.get('accuracy', 0):>7.4f} "
            f"{rec.get('precision', 0):>7.4f} "
            f"{rec.get('recall', 0):>7.4f}"
            f"{marker}"
        )
    print("=" * 72)


def main() -> None:
    """Load all saved models and generate plots for each."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    logger.info("Loading test data…")
    X_test, y_test = load_test_data()

    # Discover all .joblib files except scaler.joblib
    joblib_files = [
        f for f in os.listdir(MODEL_DIR)
        if f.endswith(".joblib") and f != "scaler.joblib"
    ]

    if not joblib_files:
        logger.error("No .joblib model files found in %s — run train.py first.", MODEL_DIR)
        return

    for fname in sorted(joblib_files):
        name = fname.replace(".joblib", "")
        path = os.path.join(MODEL_DIR, fname)
        logger.info("Evaluating %s…", name)
        try:
            model = joblib.load(path)
            plot_confusion_matrix(model, X_test, y_test, name)
            plot_roc_curve(model, X_test, y_test, name)
        except Exception as exc:
            logger.warning("  Skipping %s: %s", name, exc)

    print_comparison_table()
    logger.info("Evaluation complete. Plots saved in %s", PLOTS_DIR)


if __name__ == "__main__":
    main()
