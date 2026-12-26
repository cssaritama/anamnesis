"""Automated anti-leakage and codebook recoding verification tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    FULL_CATEGORICAL_FEATURES,
    FULL_NUMERIC_FEATURES,
    SERVING_FEATURES,
    SERVING_UNIVERSAL_FEATURES,
    STRUCTURAL_ONLY_FEATURES,
    SYMPTOM_ONLY_FEATURES,
    assert_no_leakage,
    clean_num,
    get_transition_cohort,
)


def test_no_leakage_in_all_feature_sets() -> None:
    for group in [
        SYMPTOM_ONLY_FEATURES,
        FULL_NUMERIC_FEATURES,
        FULL_CATEGORICAL_FEATURES,
        STRUCTURAL_ONLY_FEATURES,
        SERVING_FEATURES,
        SERVING_UNIVERSAL_FEATURES,
    ]:
        assert_no_leakage(group)


def test_leakage_guard_catches_wave2_and_targets() -> None:
    for bad in [["phq4_y2"], ["WAVE_Y2"], ["ANNUAL_WEIGHT_L2"], ["distressed_y2"], ["target"]]:
        with pytest.raises(ValueError, match="leakage"):
            assert_no_leakage(bad)


def test_clean_num_decodes_blanks_and_sentinels() -> None:
    raw = pd.Series([" 8 ", " ", "-98", "98", "99", "0", "10", "15", "nan"])
    out = clean_num(raw, valid_min=0, valid_max=10)
    assert out.iloc[0] == 8.0
    assert np.isnan(out.iloc[1])
    assert np.isnan(out.iloc[2])
    assert np.isnan(out.iloc[3])
    assert np.isnan(out.iloc[4])
    assert out.iloc[5] == 0.0
    assert out.iloc[6] == 10.0
    assert np.isnan(out.iloc[7])
    assert np.isnan(out.iloc[8])


def test_transition_cohort_disjoint_and_exact() -> None:
    df = pd.DataFrame({
        "completed_y2": [1, 1, 1, 1, 0],
        "distressed_y1": [0.0, 0.0, 1.0, 1.0, 0.0],
        "distressed_y2": [0.0, 1.0, 0.0, 1.0, 1.0],
    })
    onset_x, onset_y = get_transition_cohort(df, "onset")
    rec_x, rec_y = get_transition_cohort(df, "recovery")
    assert len(onset_x) == 2
    assert onset_y.tolist() == [0, 1]
    assert len(rec_x) == 2
    assert rec_y.tolist() == [1, 0]
    assert set(onset_x.index).isdisjoint(set(rec_x.index))
