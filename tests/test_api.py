"""End-to-end API, TreeSHAP additivity, conformal set, and validation tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from predict import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "HEALTHY"
    assert set(body["models_loaded"]) == {"onset", "recovery"}
    assert body["stateless_privacy"] is True


def test_index_renders_editorial_console() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "ANAMNESIS" in resp.text
    assert "findahelpline.com" in resp.text
    assert "Cohort Screening Impact Calculator" in resp.text
    assert "cohort_size" in resp.text


def test_atlas_contains_23_countries() -> None:
    resp = client.get("/atlas")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["countries"]) == 23
    israel = next(c for c in body["countries"] if c["country"] == "Israel")
    assert israel["abused_child_rate"] is None


def test_model_card_exposes_audited_metrics() -> None:
    resp = client.get("/model-card")
    assert resp.status_code == 200
    body = resp.json()
    assert "onset" in body["tasks"]
    assert "recovery" in body["tasks"]
    assert body["tasks"]["onset"]["conformal_test"]["empirical_coverage"] >= 0.85


def test_predict_onset_and_shap_additivity() -> None:
    payload = {
        "age": 24,
        "country_code": 22,
        "phq4_y1": 2,
        "mental_health_y1": 7,
        "suffering_sev_y1": 1,
        "lonely_rev_y1": 5,
        "belonging_y1": 5,
        "close_to_y1": 1,
        "people_help_y1": 7,
        "life_purpose_y1": 6,
        "hope_future_y1": 7,
        "peace_y1": 3,
        "forgive_y1": 3,
        "grateful_y1": 7,
        "expenses_secure_y1": 5,
        "days_exercise_y1": 2,
        "abused_child_y1": 0,
        "outsider_child_y1": 0,
        "emotional_stability_y1": 4.0,
        "life_balance_y1": 2,
        "discriminated_sev_y1": 1,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["task"] == "onset"
    assert 0.0 <= body["probability_calibrated"] <= 1.0
    assert body["conformal"]["certainty_tier"] in {
        "CONFIDENT_LOW", "CONFIDENT_HIGH", "ABSTAIN_UNCERTAIN"
    }
    assert body["shap_additivity_error"] < 1e-3


def test_predict_recovery_and_israel_missing_abuse() -> None:
    payload = {
        "age": 31,
        "country_code": 8,  # Israel (omits ABUSED_Y1)
        "phq4_y1": 8,
        "mental_health_y1": 4,
        "suffering_sev_y1": 2,
        "lonely_rev_y1": 7,
        "abused_child_y1": None,
        "outsider_child_y1": 0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["task"] == "recovery"
    assert body["shap_additivity_error"] < 1e-3


def test_counterfactual_endpoint() -> None:
    resp = client.post("/counterfactual", json={
        "baseline": {"age": 26, "country_code": 17, "phq4_y1": 3, "belonging_y1": 4, "life_purpose_y1": 4, "lonely_rev_y1": 7, "days_exercise_y1": 1},
        "lever_deltas": {"belonging_y1": 2, "life_purpose_y1": 2, "days_exercise_y1": 2, "lonely_rev_y1": -2},
    })
    assert resp.status_code == 200
    body = resp.json()
    assert "probability_delta_pp" in body
    assert body["probability_delta_pp"] <= 0.0
    assert "belonging_y1" in body["applied_levers"]


def test_counterfactual_spain_less_loneliness_monotonic() -> None:
    resp = client.post("/counterfactual", json={
        "baseline": {"age": 26, "country_code": 17, "phq4_y1": 3, "lonely_rev_y1": 7},
        "lever_deltas": {"lonely_rev_y1": -3},
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["probability_delta_pp"] <= 0.0


def test_batch_and_validation_rejects_bad_input() -> None:
    ok = client.post("/predict/batch", json={"records": [{"age": 25, "phq4_y1": 1}, {"age": 55, "phq4_y1": 9}]})
    assert ok.status_code == 200
    assert ok.json()["count"] == 2
    assert [r["task"] for r in ok.json()["predictions"]] == ["onset", "recovery"]

    bad = client.post("/predict", json={"age": 12, "phq4_y1": 2})
    assert bad.status_code == 422
