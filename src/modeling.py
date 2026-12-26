"""Shared modeling, calibration, split-conformal, and TreeSHAP utilities for ANAMNESIS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    log_loss,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute unweighted Expected Calibration Error (ECE) over equal-width probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Return full discrimination and calibration metrics for binary probabilities."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
        "ece": round(expected_calibration_error(y_true, y_prob), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 4),
        "prevalence": round(float(y_true.mean()), 4),
    }


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


class ProbabilityCalibrator:
    """Post-hoc binary probability calibrator ('platt', 'isotonic', or 'none')."""

    def __init__(self, method: str = "isotonic") -> None:
        if method not in {"none", "platt", "isotonic"}:
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self._model: Any = None

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=int)
        if self.method == "platt":
            lr = LogisticRegression(C=1.0, solver="lbfgs")
            lr.fit(_logit(p).reshape(-1, 1), y)
            self._model = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            iso.fit(p, y)
            self._model = iso
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.method == "none":
            return p
        if self.method == "platt":
            return self._model.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        return np.clip(self._model.predict(p), 1e-4, 1.0 - 1e-4)


@dataclass
class SplitConformalBinary:
    """Distribution-free split-conformal prediction sets for binary classification.

    Score s_i = 1 - p(y_i | x_i). At miscoverage alpha, q_hat is the finite-sample
    quantile ceil((n + 1) * (1 - alpha)) / n. For a new probability p = P(y=1 | x):
      - include 1 iff (1 - p) <= q_hat  <=>  p >= 1 - q_hat
      - include 0 iff p <= q_hat
    """

    alpha: float = 0.10
    q_hat: float = 0.90

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> SplitConformalBinary:
        p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=int)
        p_true = np.where(y == 1, p, 1.0 - p)
        scores = 1.0 - p_true
        n = len(scores)
        level = min(1.0, float(np.ceil((n + 1) * (1.0 - self.alpha)) / n))
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_set_label(self, prob_one: float) -> dict[str, Any]:
        p = float(np.clip(prob_one, 1e-6, 1.0 - 1e-6))
        include_one = (1.0 - p) <= self.q_hat
        include_zero = p <= self.q_hat
        pred_set = []
        if include_zero:
            pred_set.append(0)
        if include_one:
            pred_set.append(1)

        if pred_set == [0]:
            tier = "CONFIDENT_LOW"
        elif pred_set == [1]:
            tier = "CONFIDENT_HIGH"
        elif pred_set == [0, 1]:
            tier = "ABSTAIN_UNCERTAIN"
        else:
            # Rare edge when q_hat < 0.5; assign most likely class as review
            tier = "ABSTAIN_UNCERTAIN"
            pred_set = [0, 1]

        return {
            "prediction_set": pred_set,
            "certainty_tier": tier,
            "abstained": len(pred_set) > 1,
            "target_coverage": round(1.0 - self.alpha, 3),
            "q_hat": round(self.q_hat, 4),
        }

    def evaluate(self, y_prob: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
        p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=int)
        inc_1 = (1.0 - p) <= self.q_hat
        inc_0 = p <= self.q_hat
        covered = np.where(y == 1, inc_1, inc_0)
        set_size = inc_0.astype(int) + inc_1.astype(int)
        abstained = set_size == 2
        return {
            "target_coverage": round(1.0 - self.alpha, 4),
            "empirical_coverage": round(float(covered.mean()), 4),
            "abstention_rate": round(float(abstained.mean()), 4),
            "avg_set_size": round(float(set_size.mean()), 4),
            "q_hat": round(self.q_hat, 4),
        }


def optimize_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
    grid_min: float = 0.05,
    grid_max: float = 0.90,
    n_steps: int = 171,
) -> tuple[float, float]:
    """Minimize expected asymmetric cost per 1,000 individuals on validation predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    best_t = 0.5
    best_cost = float("inf")
    for t in np.linspace(grid_min, grid_max, n_steps):
        pred = (y_prob >= t).astype(int)
        fn = int(((y_true == 1) & (pred == 0)).sum())
        fp = int(((y_true == 0) & (pred == 1)).sum())
        cost_per_1k = (cost_fn * fn + cost_fp * fp) / n * 1000.0
        if cost_per_1k < best_cost:
            best_cost = cost_per_1k
            best_t = float(t)
    return round(best_t, 4), round(best_cost, 2)


def tree_shap_contributions(model: Any, X: pd.DataFrame, feature_names: list[str]) -> tuple[np.ndarray, float]:
    """Compute exact native TreeSHAP contributions (log-odds) for LightGBM or XGBoost."""
    model_type = type(model).__name__
    X_in = X[feature_names].copy()
    has_cat = any(isinstance(X_in[c].dtype, pd.CategoricalDtype) for c in feature_names)
    if "LGBM" in model_type:
        data = X_in if has_cat else X_in.to_numpy(dtype=np.float32)
        contribs = model.booster_.predict(data, pred_contrib=True)
        return contribs[:, :-1], float(contribs[0, -1])
    if "XGB" in model_type:
        import xgboost as xgb

        dmat = xgb.DMatrix(
            X_in if has_cat else X_in.to_numpy(dtype=np.float32),
            feature_names=feature_names,
            enable_categorical=has_cat,
        )
        contribs = model.get_booster().predict(dmat, pred_contribs=True)
        return contribs[:, :-1], float(contribs[0, -1])
    raise TypeError(f"Native TreeSHAP unsupported for model type {model_type}")
