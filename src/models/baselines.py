"""Leakage-controlled classical ML baselines on biomechanical prior features."""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_classical_baselines(task: str = "classification", random_state: int = 42) -> Dict[str, Pipeline]:
    """Return strong tabular baselines with fold-local StandardScaler (zero scaling leakage)."""
    if task in ("classification", "multiclass"):
        return {
            "RF (Biomech)": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=200,
                            max_depth=8,
                            class_weight="balanced",
                            random_state=random_state,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            "GBDT (Biomech)": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        GradientBoostingClassifier(
                            n_estimators=80,
                            max_depth=3,
                            learning_rate=0.08,
                            subsample=0.8,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "MLP (Biomech)": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        MLPClassifier(
                            hidden_layer_sizes=(64, 32),
                            alpha=1e-2,
                            max_iter=600,
                            early_stopping=True,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
        }

    return {
        "RF (Biomech)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=8,
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "GBDT (Biomech)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=150,
                        max_depth=4,
                        learning_rate=0.06,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "MLP (Biomech)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        alpha=1e-2,
                        max_iter=600,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def predict_with_uncertainty(
    model: Pipeline, X_test: np.ndarray, task: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Return point prediction (or class probs) and epistemic/entropy uncertainty."""
    if task == "multiclass":
        probs = model.predict_proba(X_test).astype(np.float32)
        p_clip = np.clip(probs, 1e-7, 1.0)
        unc = (-np.sum(p_clip * np.log(p_clip), axis=-1) / np.log(probs.shape[1])).astype(np.float32)
        return probs, unc

    if task == "classification":
        probs = model.predict_proba(X_test)[:, 1]
        unc = np.sqrt(np.clip(probs * (1.0 - probs), 1e-6, 0.25))
        return probs.astype(np.float32), unc.astype(np.float32)

    preds = model.predict(X_test).astype(np.float32)
    est = model.named_steps["model"]
    if isinstance(est, RandomForestRegressor):
        X_scaled = model.named_steps["scaler"].transform(X_test)
        tree_preds = np.stack([t.predict(X_scaled) for t in est.estimators_], axis=0)
        unc = np.std(tree_preds, axis=0).astype(np.float32)
    else:
        unc = np.full_like(preds, fill_value=float(np.std(preds) * 0.15 + 1e-3))
    return preds, unc
