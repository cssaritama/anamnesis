"""Unit tests for calibration, split-conformal coverage, and cost optimization."""

from __future__ import annotations

import numpy as np

from src.modeling import (
    ProbabilityCalibrator,
    SplitConformalBinary,
    expected_calibration_error,
    optimize_cost_threshold,
)


def test_split_conformal_meets_finite_sample_coverage() -> None:
    rng = np.random.default_rng(42)
    p = rng.uniform(0.02, 0.98, size=4000)
    y = rng.binomial(1, p)
    conf = SplitConformalBinary(alpha=0.10).fit(p[:2000], y[:2000])
    stats = conf.evaluate(p[2000:], y[2000:])
    assert 0.87 <= stats["empirical_coverage"] <= 0.93
    assert stats["target_coverage"] == 0.9


def test_calibrators_preserve_unit_interval() -> None:
    rng = np.random.default_rng(7)
    p = rng.uniform(0.01, 0.99, size=1000)
    y = rng.binomial(1, p)
    for method in ["none", "platt", "isotonic"]:
        cal = ProbabilityCalibrator(method).fit(p[:600], y[:600])
        out = cal.transform(p[600:])
        assert np.all((out >= 0.0) & (out <= 1.0))


def test_ece_zero_for_perfectly_calibrated() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, p) == 0.0


def test_cost_optimizer_lowers_threshold_under_high_fn_cost() -> None:
    rng = np.random.default_rng(99)
    p = rng.uniform(0.05, 0.95, size=2000)
    y = rng.binomial(1, p)
    t_sym, _ = optimize_cost_threshold(y, p, cost_fn=1.0, cost_fp=1.0)
    t_asym, _ = optimize_cost_threshold(y, p, cost_fn=5.0, cost_fp=1.0)
    assert t_asym < t_sym
