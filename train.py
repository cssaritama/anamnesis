"""Standalone reproducible training & evaluation pipeline for ANAMNESIS.

Trains both longitudinal PHQ-4 >= 6 transition models (Onset & Recovery),
runs multi-family benchmarking, hyperparameter tuning, feature ablations,
5-fold stratified CV, 23-fold Leave-One-Country-Out (LOCO) validation,
probability calibration, split-conformal abstention, cost-optimal thresholding,
and serializes serving bundles + full audit metadata.

Usage:
    python train.py
    python train.py --panel-path data/processed/anamnesis_panel.parquet --output-dir model
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    COUNTRY_NAMES,
    FULL_CATEGORICAL_FEATURES,
    FULL_NUMERIC_FEATURES,
    SERVING_FEATURES,
    SERVING_UNIVERSAL_FEATURES,
    STRUCTURAL_ONLY_FEATURES,
    SYMPTOM_ONLY_FEATURES,
    assert_no_leakage,
    get_transition_cohort,
)
from src.modeling import (
    ProbabilityCalibrator,
    SplitConformalBinary,
    binary_metrics,
    optimize_cost_threshold,
    tree_shap_contributions,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_PANEL = ROOT / "data" / "processed" / "anamnesis_panel.parquet"
DEFAULT_MODEL_DIR = ROOT / "model"
DEFAULT_PROFILES = ROOT / "data" / "processed" / "country_profiles.json"
DEFAULT_ATLAS = ROOT / "data" / "processed" / "atlas_results.json"
SEED = 42

COUNTRY_CODES_ORDERED: list[int] = sorted(COUNTRY_NAMES.keys())

# Domain-justified monotonicity constraints for serving features:
# +1 = higher value cannot DECREASE Onset distress risk
# -1 = higher value cannot INCREASE Onset distress risk
#  0 = unconstrained (age has cultural curvature; country is categorical)
ONSET_MONOTONE: dict[str, int] = {
    "age": 0,
    "country_code": 0,
    "phq4_y1": 1,
    "mental_health_y1": -1,
    "suffering_sev_y1": 1,
    "bodily_pain_sev_y1": 1,
    "lonely_rev_y1": 1,
    "belonging_y1": -1,
    "close_to_y1": -1,
    "people_help_y1": -1,
    "life_purpose_y1": -1,
    "hope_future_y1": -1,
    "peace_y1": -1,
    "forgive_y1": -1,
    "grateful_y1": -1,
    "expenses_secure_y1": -1,
    "days_exercise_y1": -1,
    "abused_child_y1": 1,
    "outsider_child_y1": 1,
    "emotional_stability_y1": -1,
    "life_balance_y1": -1,
    "discriminated_sev_y1": 1,
}


def _monotone_tuple(feature_names: list[str], task: str) -> tuple[int, ...]:
    sign = 1 if task == "onset" else -1
    return tuple(ONSET_MONOTONE.get(f, 0) * sign for f in feature_names)


def _prepare_serving_frame(df: pd.DataFrame, feature_names: list[str], cat_country: bool = True) -> pd.DataFrame:
    out = df[feature_names].copy()
    for col in feature_names:
        if col == "country_code" and cat_country:
            out[col] = pd.Categorical(out[col].astype("Int64"), categories=COUNTRY_CODES_ORDERED)
        else:
            out[col] = out[col].astype("float32")
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _stratified_split(cohort: pd.DataFrame, y: pd.Series, seed: int = SEED):
    """60 / 20 / 20 split stratified jointly on (country_code, target)."""
    strat = cohort["country_code"].astype(str) + "_" + y.astype(str)
    # Collapse rare strata (<5 rows) safely to target alone
    vc = strat.value_counts()
    strat = strat.where(strat.map(vc) >= 5, "rare_" + y.astype(str))
    idx = np.arange(len(cohort))
    idx_full_train, idx_test = train_test_split(
        idx, test_size=0.20, random_state=seed, stratify=strat
    )
    strat_ft = strat.iloc[idx_full_train]
    vc_ft = strat_ft.value_counts()
    strat_ft = strat_ft.where(strat_ft.map(vc_ft) >= 2, "rare_" + y.iloc[idx_full_train].astype(str))
    idx_train, idx_val = train_test_split(
        idx_full_train, test_size=0.25, random_state=seed, stratify=strat_ft
    )
    return idx_train, idx_val, idx_test, idx_full_train


def _make_lr_pipeline(C: float = 0.2, use_country_ohe: bool = True) -> Pipeline:
    num_cols = [f for f in SERVING_FEATURES if f != "country_code"]
    if use_country_ohe:
        prep = ColumnTransformer([
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), num_cols),
            ("cat", OneHotEncoder(categories=[COUNTRY_CODES_ORDERED], handle_unknown="ignore", sparse_output=False), ["country_code"]),
        ])
    else:
        prep = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
    return Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(C=C, max_iter=1000, random_state=SEED)),
    ])


def _make_rf_pipeline(max_depth: int = 12, min_samples_leaf: int = 20) -> Pipeline:
    num_cols = [f for f in SERVING_FEATURES if f != "country_code"]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", OneHotEncoder(categories=[COUNTRY_CODES_ORDERED], handle_unknown="ignore", sparse_output=False), ["country_code"]),
    ])
    return Pipeline([
        ("prep", prep),
        ("clf", RandomForestClassifier(
            n_estimators=220,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features="sqrt",
            n_jobs=-1,
            random_state=SEED,
        )),
    ])


def _make_full_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ])


def _lgb_model(params: dict[str, Any] | None = None) -> lgb.LGBMClassifier:
    base = {
        "n_estimators": 450,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_child_samples": 60,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.80,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    if params:
        base.update(params)
    return lgb.LGBMClassifier(**base)


def _xgb_model(params: dict[str, Any] | None = None, enable_categorical: bool = False) -> xgb.XGBClassifier:
    base = {
        "n_estimators": 450,
        "learning_rate": 0.04,
        "max_depth": 5,
        "min_child_weight": 15,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "eval_metric": "logloss",
        "tree_method": "hist",
        "enable_categorical": enable_categorical,
        "random_state": SEED,
        "n_jobs": -1,
    }
    if params:
        base.update(params)
    return xgb.XGBClassifier(**base)


def _fit_calibration(val_y: np.ndarray, val_prob: np.ndarray) -> tuple[ProbabilityCalibrator, str]:
    """Select best calibration method with a parsimony guard to prevent isotonic overfitting."""
    raw_m = binary_metrics(val_y, val_prob)
    best_method = "none"
    best_cal = ProbabilityCalibrator("none").fit(val_prob, val_y)
    best_score = raw_m["brier"] + 0.25 * raw_m["ece"]

    for method in ["platt", "isotonic"]:
        cal = ProbabilityCalibrator(method).fit(val_prob, val_y)
        p_cal = cal.transform(val_prob)
        m = binary_metrics(val_y, p_cal)
        score = m["brier"] + 0.25 * m["ece"]
        # Require meaningful improvement over raw probabilities to justify extra complexity
        if (score + 0.0008 < best_score) or (raw_m["ece"] - m["ece"] >= 0.008 and m["brier"] <= raw_m["brier"] + 0.0003):
            best_score = score
            best_method = method
            best_cal = cal
    return best_cal, best_method


def _reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() >= 25:
            out.append({
                "bin_low": round(float(bins[i]), 2),
                "bin_high": round(float(bins[i + 1]), 2),
                "mean_pred": round(float(y_prob[mask].mean()), 4),
                "observed_rate": round(float(y_true[mask].mean()), 4),
                "count": int(mask.sum()),
            })
    return out


def _tune_lgb_and_xgb(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Structured hyperparameter grid evaluation for LightGBM and XGBoost."""
    tuning_log: list[dict[str, Any]] = []

    lgb_grid = [
        {"num_leaves": 15, "learning_rate": 0.04, "min_child_samples": 100, "colsample_bytree": 0.75},
        {"num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 80, "colsample_bytree": 0.80},
        {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 60, "colsample_bytree": 0.70},
        {"num_leaves": 63, "learning_rate": 0.03, "min_child_samples": 120, "colsample_bytree": 0.75},
    ]
    best_lgb_params: dict[str, Any] = {}
    best_lgb_ll = float("inf")
    for cfg in lgb_grid:
        m = _lgb_model({**cfg, "n_estimators": 800})
        m.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        p = m.predict_proba(X_va)[:, 1]
        metrics = binary_metrics(y_va, p)
        best_n = int(m.best_iteration_ or 350)
        tuning_log.append({"family": "LightGBM", "params": {**cfg, "n_estimators": best_n}, **metrics})
        if metrics["log_loss"] < best_lgb_ll:
            best_lgb_ll = metrics["log_loss"]
            best_lgb_params = {**cfg, "n_estimators": best_n}

    xgb_grid = [
        {"max_depth": 3, "learning_rate": 0.04, "min_child_weight": 20, "colsample_bytree": 0.75},
        {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 25, "colsample_bytree": 0.80},
        {"max_depth": 5, "learning_rate": 0.03, "min_child_weight": 20, "colsample_bytree": 0.70},
        {"max_depth": 6, "learning_rate": 0.03, "min_child_weight": 35, "colsample_bytree": 0.70},
    ]
    best_xgb_params: dict[str, Any] = {}
    best_xgb_ll = float("inf")
    for cfg in xgb_grid:
        m = _xgb_model({**cfg, "n_estimators": 800, "early_stopping_rounds": 40}, enable_categorical=True)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        p = m.predict_proba(X_va)[:, 1]
        metrics = binary_metrics(y_va, p)
        best_n = int((m.best_iteration or 300) + 1)
        tuning_log.append({"family": "XGBoost", "params": {**cfg, "n_estimators": best_n}, **metrics})
        if metrics["log_loss"] < best_xgb_ll:
            best_xgb_ll = metrics["log_loss"]
            best_xgb_params = {**cfg, "n_estimators": best_n}

    return best_lgb_params, best_xgb_params, tuning_log


def _run_loco_audit(
    cohort: pd.DataFrame,
    y: np.ndarray,
    feature_cols: list[str],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """23-fold Leave-One-Country-Out audit using universal (country-free) features."""
    assert "country_code" not in feature_cols
    results = []
    codes = sorted(int(c) for c in cohort["country_code"].unique())
    X_all = cohort[feature_cols].astype("float32")
    c_arr = cohort["country_code"].to_numpy()
    for code in codes:
        te_mask = c_arr == code
        tr_mask = ~te_mask
        if y[te_mask].sum() < 10 or (1 - y[te_mask]).sum() < 10:
            continue
        m = _lgb_model(params)
        m.fit(X_all.iloc[tr_mask], y[tr_mask])
        p = m.predict_proba(X_all.iloc[te_mask])[:, 1]
        met = binary_metrics(y[te_mask], p)
        results.append({
            "country_code": code,
            "country": COUNTRY_NAMES.get(code, str(code)),
            "n_test": int(te_mask.sum()),
            "mean_pred": round(float(p.mean()), 4),
            "observed_rate": met["prevalence"],
            "calibration_gap": round(float(p.mean() - y[te_mask].mean()), 4),
            "roc_auc": met["roc_auc"],
            "pr_auc": met["pr_auc"],
            "brier": met["brier"],
        })
    return results


def train_task(panel: pd.DataFrame, task: str, cost_fn: float, cost_fp: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run complete benchmark, ablation, calibration, conformal & LOCO pipeline for one task."""
    t0 = time.time()
    print(f"\n{'='*72}\nTASK: {task.upper()} (cost_fn={cost_fn}, cost_fp={cost_fp})\n{'='*72}")
    assert_no_leakage(SYMPTOM_ONLY_FEATURES)
    assert_no_leakage(STRUCTURAL_ONLY_FEATURES)
    assert_no_leakage(SERVING_FEATURES)
    assert_no_leakage(SERVING_UNIVERSAL_FEATURES)
    assert_no_leakage(FULL_NUMERIC_FEATURES + FULL_CATEGORICAL_FEATURES)

    cohort, y_s = get_transition_cohort(panel, task)
    y = y_s.to_numpy(dtype=int)
    idx_tr, idx_va, idx_te, idx_ft = _stratified_split(cohort, y_s, seed=SEED)
    print(f"Cohort N={len(cohort):,} | event_rate={y.mean()*100:.2f}% | train={len(idx_tr):,} val={len(idx_va):,} test={len(idx_te):,}")

    # 1. Ablations (validation set) to quantify genuine non-trivial signal
    ablations: dict[str, dict[str, float]] = {}

    lr_sym = _make_lr_pipeline(C=0.5, use_country_ohe=False)
    lr_sym.fit(cohort.iloc[idx_tr][SYMPTOM_ONLY_FEATURES], y[idx_tr])
    ablations["symptom_only_lr"] = binary_metrics(y[idx_va], lr_sym.predict_proba(cohort.iloc[idx_va][SYMPTOM_ONLY_FEATURES])[:, 1])

    lgb_struct = _lgb_model({"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.04})
    lgb_struct.fit(cohort.iloc[idx_tr][STRUCTURAL_ONLY_FEATURES].astype("float32"), y[idx_tr])
    ablations["structural_no_symptoms_lgb"] = binary_metrics(
        y[idx_va], lgb_struct.predict_proba(cohort.iloc[idx_va][STRUCTURAL_ONLY_FEATURES].astype("float32"))[:, 1]
    )

    lgb_univ = _lgb_model({"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.04})
    lgb_univ.fit(cohort.iloc[idx_tr][SERVING_UNIVERSAL_FEATURES].astype("float32"), y[idx_tr])
    ablations["serving_21_universal_lgb"] = binary_metrics(
        y[idx_va], lgb_univ.predict_proba(cohort.iloc[idx_va][SERVING_UNIVERSAL_FEATURES].astype("float32"))[:, 1]
    )

    full_cols = FULL_NUMERIC_FEATURES + FULL_CATEGORICAL_FEATURES
    prep_full = _make_full_preprocessor(FULL_NUMERIC_FEATURES, FULL_CATEGORICAL_FEATURES)
    X_tr_full = prep_full.fit_transform(cohort.iloc[idx_tr][full_cols])
    X_va_full = prep_full.transform(cohort.iloc[idx_va][full_cols])
    lgb_full = _lgb_model({"n_estimators": 350, "num_leaves": 31, "learning_rate": 0.04})
    lgb_full.fit(X_tr_full, y[idx_tr])
    ablations["full_76_features_lgb"] = binary_metrics(y[idx_va], lgb_full.predict_proba(X_va_full)[:, 1])

    # 2. Multi-family benchmark on distilled serving schema (22 real UI-mapped features)
    # Use proper categorical encoding (OHE for LR/RF; native category dtype for LightGBM/XGBoost)
    X_tr_raw = cohort.iloc[idx_tr][SERVING_FEATURES].copy()
    X_va_raw = cohort.iloc[idx_va][SERVING_FEATURES].copy()
    X_tr = _prepare_serving_frame(cohort.iloc[idx_tr], SERVING_FEATURES, cat_country=True)
    X_va = _prepare_serving_frame(cohort.iloc[idx_va], SERVING_FEATURES, cat_country=True)
    X_te = _prepare_serving_frame(cohort.iloc[idx_te], SERVING_FEATURES, cat_country=True)
    X_ft = _prepare_serving_frame(cohort.iloc[idx_ft], SERVING_FEATURES, cat_country=True)

    benchmark: dict[str, dict[str, float]] = {}

    lr_base = _make_lr_pipeline(C=0.2, use_country_ohe=True)
    lr_base.fit(X_tr_raw, y[idx_tr])
    benchmark["LogisticRegression"] = binary_metrics(y[idx_va], lr_base.predict_proba(X_va_raw)[:, 1])

    rf = _make_rf_pipeline(max_depth=12, min_samples_leaf=20)
    rf.fit(X_tr_raw, y[idx_tr])
    benchmark["RandomForest"] = binary_metrics(y[idx_va], rf.predict_proba(X_va_raw)[:, 1])

    hgb = HistGradientBoostingClassifier(
        max_iter=350, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=60,
        l2_regularization=5.0, categorical_features=[SERVING_FEATURES.index("country_code")],
        random_state=SEED,
    )
    hgb.fit(X_tr_raw.astype("float32"), y[idx_tr])
    benchmark["HistGradientBoosting"] = binary_metrics(y[idx_va], hgb.predict_proba(X_va_raw.astype("float32"))[:, 1])

    # Unconstrained tuning (native categorical country_code)
    best_lgb_params, best_xgb_params, tuning_log = _tune_lgb_and_xgb(X_tr, y[idx_tr], X_va, y[idx_va])

    lgb_tuned = _lgb_model(best_lgb_params)
    lgb_tuned.fit(X_tr, y[idx_tr])
    p_va_lgb = lgb_tuned.predict_proba(X_va)[:, 1]
    benchmark["LightGBM_tuned"] = binary_metrics(y[idx_va], p_va_lgb)

    xgb_tuned = _xgb_model(best_xgb_params, enable_categorical=True)
    xgb_tuned.fit(X_tr, y[idx_tr])
    p_va_xgb = xgb_tuned.predict_proba(X_va)[:, 1]
    benchmark["XGBoost_tuned"] = binary_metrics(y[idx_va], p_va_xgb)

    # Monotonicity-constrained challengers (guarantees sensible counterfactual lever directions!)
    mc_tuple = _monotone_tuple(SERVING_FEATURES, task)
    lgb_mono_params = {**best_lgb_params, "monotone_constraints": list(mc_tuple)}
    lgb_mono = _lgb_model(lgb_mono_params)
    lgb_mono.fit(X_tr, y[idx_tr])
    p_va_lgb_mono = lgb_mono.predict_proba(X_va)[:, 1]
    benchmark["LightGBM_monotonic"] = binary_metrics(y[idx_va], p_va_lgb_mono)

    xgb_mono_params = {**best_xgb_params, "monotone_constraints": mc_tuple}
    xgb_mono = _xgb_model(xgb_mono_params, enable_categorical=True)
    xgb_mono.fit(X_tr, y[idx_tr])
    p_va_xgb_mono = xgb_mono.predict_proba(X_va)[:, 1]
    benchmark["XGBoost_monotonic"] = binary_metrics(y[idx_va], p_va_xgb_mono)

    # Prefer monotonic model if within 0.006 ROC-AUC of best unconstrained (production safety!)
    candidates = [
        ("LightGBM_tuned", best_lgb_params, lambda p: _lgb_model(p), p_va_lgb, lgb_tuned, False),
        ("XGBoost_tuned", best_xgb_params, lambda p: _xgb_model(p, enable_categorical=True), p_va_xgb, xgb_tuned, False),
        ("LightGBM_monotonic", lgb_mono_params, lambda p: _lgb_model(p), p_va_lgb_mono, lgb_mono, True),
        ("XGBoost_monotonic", xgb_mono_params, lambda p: _xgb_model(p, enable_categorical=True), p_va_xgb_mono, xgb_mono, True),
    ]
    best_unconst_auc = max(benchmark["LightGBM_tuned"]["roc_auc"], benchmark["XGBoost_tuned"]["roc_auc"])
    mono_cands = [c for c in candidates if c[5] and benchmark[c[0]]["roc_auc"] >= best_unconst_auc - 0.006]
    if mono_cands:
        winner = min(mono_cands, key=lambda c: benchmark[c[0]]["log_loss"])
    else:
        winner = min(candidates, key=lambda c: benchmark[c[0]]["log_loss"])
    winner_name, winner_params, winner_factory, p_va_raw, winner_val_model, winner_is_mono = winner
    print(f"  Monotonic trade-off check: unconst_best_auc={best_unconst_auc:.4f} | lgb_mono={benchmark['LightGBM_monotonic']['roc_auc']:.4f} | xgb_mono={benchmark['XGBoost_monotonic']['roc_auc']:.4f} -> selected {winner_name}")

    ablations["serving_22_country_aware"] = benchmark[winner_name]
    print(f"Selected winner: {winner_name} | val ROC-AUC={benchmark[winner_name]['roc_auc']:.4f} | val PR-AUC={benchmark[winner_name]['pr_auc']:.4f} | val log_loss={benchmark[winner_name]['log_loss']:.4f}")
    print(f"  Ablation symptom-only LR:       ROC-AUC={ablations['symptom_only_lr']['roc_auc']:.4f}")
    print(f"  Ablation structural-only LGB:   ROC-AUC={ablations['structural_no_symptoms_lgb']['roc_auc']:.4f}")
    print(f"  Ablation serving-22 (UI):       ROC-AUC={ablations['serving_22_country_aware']['roc_auc']:.4f}")
    print(f"  Ablation full-76 (research):    ROC-AUC={ablations['full_76_features_lgb']['roc_auc']:.4f}")

    # 3. Calibration + Split-Conformal + Cost Threshold (strictly fit on validation set)
    calibrator, cal_method = _fit_calibration(y[idx_va], p_va_raw)
    p_va_cal = calibrator.transform(p_va_raw)
    conformal = SplitConformalBinary(alpha=0.10).fit(p_va_cal, y[idx_va])
    opt_threshold, val_cost = optimize_cost_threshold(y[idx_va], p_va_cal, cost_fn=cost_fn, cost_fp=cost_fp)
    default_cost = optimize_cost_threshold(y[idx_va], p_va_cal, cost_fn=cost_fn, cost_fp=cost_fp, grid_min=0.5, grid_max=0.5, n_steps=1)[1]
    print(f"Calibration: {cal_method} | val Brier {binary_metrics(y[idx_va], p_va_raw)['brier']:.4f} -> {binary_metrics(y[idx_va], p_va_cal)['brier']:.4f} | ECE -> {binary_metrics(y[idx_va], p_va_cal)['ece']:.4f}")
    print(f"Conformal alpha=0.10 q_hat={conformal.q_hat:.4f} | Optimal tau*={opt_threshold:.4f} (cost {default_cost:.1f} -> {val_cost:.1f} / 1k)")

    # 4. 5-Fold Stratified CV on full_train (train + val)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_rows = []
    for fold, (ftr, fva) in enumerate(skf.split(X_ft, y[idx_ft]), start=1):
        fm = winner_factory(winner_params)
        fm.fit(X_ft.iloc[ftr], y[idx_ft][ftr])
        fp = fm.predict_proba(X_ft.iloc[fva])[:, 1]
        cv_rows.append({"fold": fold, **binary_metrics(y[idx_ft][fva], fp, threshold=opt_threshold)})
    cv_aucs = [r["roc_auc"] for r in cv_rows]
    cv_prs = [r["pr_auc"] for r in cv_rows]
    print(f"5-Fold CV ROC-AUC: {np.mean(cv_aucs):.4f} +/- {np.std(cv_aucs):.4f} | PR-AUC: {np.mean(cv_prs):.4f} +/- {np.std(cv_prs):.4f}")

    # 5. Evaluate ONCE on untouched hold-out test set (fit calibrator/conformal strictly from val!)
    # Note: winner_val_model was fit on train only, so calibrator & conformal learned from val remain exact;
    # re-evaluating on untouched test preserves valid finite-sample conformal guarantees!
    p_te_raw = winner_val_model.predict_proba(X_te)[:, 1]
    p_te_cal = calibrator.transform(p_te_raw)
    test_metrics_raw = binary_metrics(y[idx_te], p_te_raw, threshold=opt_threshold)
    test_metrics_cal = binary_metrics(y[idx_te], p_te_cal, threshold=opt_threshold)
    conformal_test = conformal.evaluate(p_te_cal, y[idx_te])
    test_cost_default = optimize_cost_threshold(y[idx_te], p_te_cal, cost_fn=cost_fn, cost_fp=cost_fp, grid_min=0.5, grid_max=0.5, n_steps=1)[1]
    test_cost_opt = optimize_cost_threshold(y[idx_te], p_te_cal, cost_fn=cost_fn, cost_fp=cost_fp, grid_min=opt_threshold, grid_max=opt_threshold, n_steps=1)[1]
    y_te_pred = (p_te_cal >= opt_threshold).astype(int)
    tp = int(((y[idx_te] == 1) & (y_te_pred == 1)).sum())
    fp = int(((y[idx_te] == 0) & (y_te_pred == 1)).sum())
    fn = int(((y[idx_te] == 1) & (y_te_pred == 0)).sum())
    tn = int(((y[idx_te] == 0) & (y_te_pred == 0)).sum())
    recall_opt = tp / max(1, tp + fn)
    precision_opt = tp / max(1, tp + fp)

    # Also evaluate symptom-only baseline on untouched test set for strict falsification check
    sym_test = binary_metrics(y[idx_te], lr_sym.predict_proba(cohort.iloc[idx_te][SYMPTOM_ONLY_FEATURES])[:, 1])

    print(f"TEST (untouched N={len(idx_te):,}): ROC-AUC={test_metrics_cal['roc_auc']:.4f} | PR-AUC={test_metrics_cal['pr_auc']:.4f} | Brier={test_metrics_cal['brier']:.4f} | ECE={test_metrics_cal['ece']:.4f}")
    print(f"  vs Symptom-only LR test ROC-AUC={sym_test['roc_auc']:.4f} (gain={test_metrics_cal['roc_auc'] - sym_test['roc_auc']:+.4f})")
    print(f"  Conformal coverage={conformal_test['empirical_coverage']*100:.2f}% (target 90.0%) | abstention={conformal_test['abstention_rate']*100:.1f}%")
    print(f"  Confusion @ tau*={opt_threshold}: TP={tp} FP={fp} FN={fn} TN={tn} | Recall={recall_opt*100:.1f}% Precision={precision_opt*100:.1f}% | Cost {test_cost_default:.1f} -> {test_cost_opt:.1f}/1k")

    # 6. Global TreeSHAP importance on test sample (2,500 rows)
    shap_sample = X_te.sample(n=min(2500, len(X_te)), random_state=SEED)
    shap_vals, _ = tree_shap_contributions(winner_val_model, shap_sample, SERVING_FEATURES)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_ranking = [
        {"feature": f, "mean_abs_shap": round(float(v), 5)}
        for f, v in sorted(zip(SERVING_FEATURES, mean_abs_shap), key=lambda kv: -kv[1])
    ]

    # 7. Refit final production model on train (preserves exact val calibrator/conformal pairing)
    # Wait: keep winner_val_model as the served artifact so conformal guarantee matches calibrator identically!
    medians = {
        f: round(float(X_tr_raw[f].median()), 4) for f in SERVING_FEATURES if f != "country_code"
    }

    # 8. 23-fold Leave-One-Country-Out audit (universal features only)
    loco = _run_loco_audit(
        cohort.iloc[idx_ft], y[idx_ft], SERVING_UNIVERSAL_FEATURES,
        {"n_estimators": 260, "num_leaves": 31, "learning_rate": 0.04},
    )
    loco_aucs = [r["roc_auc"] for r in loco]
    print(f"23-Country LOCO ROC-AUC: mean={np.mean(loco_aucs):.4f} min={np.min(loco_aucs):.4f} max={np.max(loco_aucs):.4f}")

    # 9. Cost threshold sweep curve (for editorial figure)
    curve_rows = []
    for t in np.linspace(0.05, 0.85, 41):
        pred = (p_te_cal >= t).astype(int)
        _fn = int(((y[idx_te] == 1) & (pred == 0)).sum())
        _fp = int(((y[idx_te] == 0) & (pred == 1)).sum())
        _tp = int(((y[idx_te] == 1) & (pred == 1)).sum())
        curve_rows.append({
            "threshold": round(float(t), 3),
            "cost_per_1k": round((cost_fn * _fn + cost_fp * _fp) / len(idx_te) * 1000.0, 2),
            "recall": round(_tp / max(1, _tp + _fn), 4),
            "precision": round(_tp / max(1, _tp + _fp), 4),
        })

    bundle = {
        "task": task,
        "model_name": winner_name,
        "monotonic_constrained": bool(winner_is_mono),
        "categorical_country": True,
        "country_categories": COUNTRY_CODES_ORDERED,
        "model": winner_val_model,
        "calibrator": calibrator,
        "calibration_method": cal_method,
        "conformal": conformal,
        "decision_threshold": opt_threshold,
        "feature_names": SERVING_FEATURES,
        "medians": medians,
        "cost_fn": cost_fn,
        "cost_fp": cost_fp,
        "train_n": len(idx_tr),
        "val_n": len(idx_va),
        "test_n": len(idx_te),
    }

    report = {
        "task": task,
        "cohort_n": len(cohort),
        "event_rate": round(float(y.mean()), 4),
        "split_counts": {"train": len(idx_tr), "val": len(idx_va), "test": len(idx_te)},
        "winner_model": winner_name,
        "winner_params": winner_params,
        "calibration_method": cal_method,
        "decision_threshold": opt_threshold,
        "cost_params": {"cost_fn": cost_fn, "cost_fp": cost_fp},
        "ablations_val": ablations,
        "benchmark_val": benchmark,
        "tuning_log": tuning_log,
        "cv_5fold": {
            "folds": cv_rows,
            "roc_auc_mean": round(float(np.mean(cv_aucs)), 4),
            "roc_auc_std": round(float(np.std(cv_aucs)), 4),
            "pr_auc_mean": round(float(np.mean(cv_prs)), 4),
            "pr_auc_std": round(float(np.std(cv_prs)), 4),
        },
        "test_metrics_raw": test_metrics_raw,
        "test_metrics_calibrated": test_metrics_cal,
        "test_symptom_only_lr_baseline": sym_test,
        "conformal_test": conformal_test,
        "test_confusion": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": round(recall_opt, 4),
            "precision": round(precision_opt, 4),
            "cost_per_1k_default_050": test_cost_default,
            "cost_per_1k_optimal": test_cost_opt,
        },
        "reliability_bins_raw": _reliability_bins(y[idx_te], p_te_raw),
        "reliability_bins_calibrated": _reliability_bins(y[idx_te], p_te_cal),
        "cost_curve_test": curve_rows,
        "shap_global_importance": shap_ranking,
        "loco_23_countries": loco,
        "loco_summary": {
            "n_countries": len(loco),
            "roc_auc_mean": round(float(np.mean(loco_aucs)), 4),
            "roc_auc_std": round(float(np.std(loco_aucs)), 4),
            "roc_auc_min": round(float(np.min(loco_aucs)), 4),
            "roc_auc_max": round(float(np.max(loco_aucs)), 4),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    return bundle, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ANAMNESIS Onset and Recovery models.")
    parser.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--profiles-path", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--atlas-path", type=Path, default=DEFAULT_ATLAS)
    args = parser.parse_args()

    if not args.panel_path.exists():
        raise FileNotFoundError(
            f"Panel not found at {args.panel_path}. Run `python -m src.prepare_data` first."
        )

    panel = pd.read_parquet(args.panel_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    onset_bundle, onset_report = train_task(panel, "onset", cost_fn=5.0, cost_fp=1.0)
    recovery_bundle, recovery_report = train_task(panel, "recovery", cost_fn=2.0, cost_fp=1.0)

    onset_path = args.output_dir / "anamnesis_onset.joblib"
    rec_path = args.output_dir / "anamnesis_recovery.joblib"
    joblib.dump(onset_bundle, onset_path, compress=3)
    joblib.dump(recovery_bundle, rec_path, compress=3)

    metadata = {
        "project": "ANAMNESIS",
        "version": "1.0.0",
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "seed": SEED,
        "dataset": {
            "name": "Global Flourishing Study (Waves 1 & 2, Non-Sensitive)",
            "license": "CC BY 4.0",
            "doi_parent": "https://doi.org/10.17605/OSF.IO/3JTZ8",
            "doi_wave2": "https://doi.org/10.17605/OSF.IO/C8HBK",
            "panel_rows": len(panel),
            "panel_completed_y2": int((panel["completed_y2"] == 1).sum()),
            "panel_sha256": _sha256(args.panel_path),
        },
        "artifacts": {
            "onset_model": onset_path.name,
            "onset_sha256": _sha256(onset_path),
            "onset_size_mb": round(onset_path.stat().st_size / 1e6, 3),
            "recovery_model": rec_path.name,
            "recovery_sha256": _sha256(rec_path),
            "recovery_size_mb": round(rec_path.stat().st_size / 1e6, 3),
        },
        "tasks": {
            "onset": onset_report,
            "recovery": recovery_report,
        },
    }
    meta_path = args.output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Merge LOCO metrics into Global Atlas dataset for live UI
    if args.profiles_path.exists():
        profiles = json.loads(args.profiles_path.read_text(encoding="utf-8"))
        loco_on = {r["country_code"]: r for r in onset_report["loco_23_countries"]}
        loco_rc = {r["country_code"]: r for r in recovery_report["loco_23_countries"]}
        for row in profiles["countries"]:
            cc = row["country_code"]
            row["loco_onset_auc"] = loco_on[cc]["roc_auc"] if cc in loco_on else None
            row["loco_onset_cal_gap"] = loco_on[cc]["calibration_gap"] if cc in loco_on else None
            row["loco_recovery_auc"] = loco_rc[cc]["roc_auc"] if cc in loco_rc else None
            row["loco_recovery_cal_gap"] = loco_rc[cc]["calibration_gap"] if cc in loco_rc else None
        args.atlas_path.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
        print(f"\n[ok] Saved atlas data: {args.atlas_path}")

    print(f"[ok] Saved artifacts in {args.output_dir}:")
    print(f"     {onset_path.name}: {metadata['artifacts']['onset_size_mb']} MB")
    print(f"     {rec_path.name}: {metadata['artifacts']['recovery_size_mb']} MB")
    print(f"     {meta_path.name}")


if __name__ == "__main__":
    main()
