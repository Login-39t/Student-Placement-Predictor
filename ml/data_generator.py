"""
ml/data_generator.py
--------------------
Generates a realistic synthetic student placement dataset of 10,000 samples.

Features:
- 9 input features matching the original schema
- ~35% class-imbalance (not placed) via an adjusted probability threshold
- Gaussian noise added to probability scores for realistic variation
- Correlated feature generation (e.g., high CGPA students tend to have
  better DSA scores) to mimic real-world patterns

Usage:
    from ml.data_generator import generate_dataset
    df = generate_dataset(n_samples=10000, seed=42)
"""

import numpy as np
import pandas as pd


def generate_dataset(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic student placement dataset.

    Args:
        n_samples: Number of student records to generate.
        seed:      Random seed for reproducibility.

    Returns:
        A pandas DataFrame with 9 feature columns and a binary 'placed' target.
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    #  Core academic profile — slightly correlated
    # ------------------------------------------------------------------ #
    cgpa: np.ndarray = rng.normal(7.2, 1.2, n_samples).clip(4.0, 10.0)

    # IQ loosely correlated with CGPA
    iq_noise: np.ndarray = rng.normal(0, 10, n_samples)
    iq: np.ndarray = (100 + (cgpa - 7.2) * 2 + iq_noise).clip(70, 160)

    # DSA score: CGPA drives ~40%, rest is independent practice
    dsa_base: np.ndarray = (cgpa - 4.0) / 6.0 * 40 + rng.normal(50, 18, n_samples)
    dsa_score: np.ndarray = dsa_base.clip(0, 100)

    # Core CS score: correlated with DSA
    core_cs_noise: np.ndarray = rng.normal(0, 12, n_samples)
    core_cs_score: np.ndarray = (dsa_score * 0.5 + rng.normal(40, 15, n_samples) * 0.5 + core_cs_noise).clip(0, 100)

    # Aptitude: mildly correlated with IQ
    aptitude_noise: np.ndarray = rng.normal(0, 12, n_samples)
    aptitude_score: np.ndarray = ((iq - 70) / 90 * 50 + rng.normal(45, 15, n_samples) * 0.5 + aptitude_noise).clip(0, 100)

    # ------------------------------------------------------------------ #
    #  Activity-based features
    # ------------------------------------------------------------------ #
    internships: np.ndarray = rng.choice([0, 1, 2, 3, 4], n_samples, p=[0.30, 0.35, 0.20, 0.10, 0.05])
    projects_completed: np.ndarray = rng.choice(range(9), n_samples, p=[0.05, 0.10, 0.15, 0.20, 0.20, 0.15, 0.08, 0.05, 0.02])
    hackathons_won: np.ndarray = rng.choice([0, 1, 2, 3], n_samples, p=[0.55, 0.30, 0.10, 0.05])
    communication_skill: np.ndarray = rng.integers(3, 11, n_samples)

    # ------------------------------------------------------------------ #
    #  Placement probability function
    # ------------------------------------------------------------------ #
    prob: np.ndarray = (
        (cgpa - 4.0) / 6.0          * 0.20
        + (dsa_score / 100.0)       * 0.25
        + (core_cs_score / 100.0)   * 0.15
        + (projects_completed / 8.0)* 0.15
        + (internships / 4.0)       * 0.10
        + (hackathons_won / 3.0)    * 0.05
        + (communication_skill - 3) / 7.0 * 0.05
        + (aptitude_score / 100.0)  * 0.05
    )

    # Add realistic noise (σ=0.10)
    noise: np.ndarray = rng.normal(0, 0.10, n_samples)
    prob_noisy: np.ndarray = (prob + noise).clip(0.0, 1.0)

    # Threshold at 0.50 gives ~65% placed / ~35% not placed
    placed: np.ndarray = (prob_noisy > 0.50).astype(int)

    df = pd.DataFrame({
        "cgpa": np.round(cgpa, 2),
        "iq": np.round(iq, 1),
        "internships": internships.astype(int),
        "communication_skill": communication_skill.astype(int),
        "dsa_score": np.round(dsa_score, 1),
        "core_cs_score": np.round(core_cs_score, 1),
        "projects_completed": projects_completed.astype(int),
        "hackathons_won": hackathons_won.astype(int),
        "aptitude_score": np.round(aptitude_score, 1),
        "placed": placed,
    })

    not_placed_pct = (placed == 0).mean() * 100
    placed_pct = (placed == 1).mean() * 100
    print(f"[data_generator] Generated {n_samples} samples | "
          f"Placed: {placed_pct:.1f}% | Not Placed: {not_placed_pct:.1f}%")

    return df


if __name__ == "__main__":
    df = generate_dataset(10000)
    print(df.describe())
    print(df["placed"].value_counts())
