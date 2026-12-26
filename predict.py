"""FastAPI inference microservice and editorial web console for ANAMNESIS.

Endpoints:
    GET  /                -> Editorial web console (The Mirror · Global Atlas · Evidence)
    GET  /health          -> Service health & loaded artifact summary
    GET  /atlas           -> 23-country aggregate profiles + unseen-country LOCO metrics
    GET  /model-card      -> Full audited metrics, ablations, calibration & conformal metadata
    POST /predict         -> Single-profile Onset or Recovery probability, conformal set & TreeSHAP
    POST /counterfactual  -> Baseline vs. modified-lever delta on the same trajectory model
    POST /predict/batch   -> Batch scoring (up to 500 records)

Privacy invariant:
    Stateless inference only. No request payload, cookie, or identifier is persisted or logged.
"""

from __future__ import annotations

import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.modeling import tree_shap_contributions

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
ATLAS_PATH = ROOT / "data" / "processed" / "atlas_results.json"
META_PATH = MODEL_DIR / "metadata.json"

FEATURE_META: dict[str, dict[str, Any]] = {
    "age": {"label": "Age", "unit": "years", "min": 18, "max": 99},
    "country_code": {"label": "Country baseline context", "unit": "code", "min": 1, "max": 25},
    "phq4_y1": {"label": "Recent distress screen (PHQ-4)", "unit": "0-12", "min": 0, "max": 12},
    "mental_health_y1": {"label": "Self-rated mental health", "unit": "0-10", "min": 0, "max": 10},
    "suffering_sev_y1": {"label": "Overall suffering severity", "unit": "0-3", "min": 0, "max": 3},
    "bodily_pain_sev_y1": {"label": "Bodily pain (past 4 weeks)", "unit": "0-3", "min": 0, "max": 3},
    "lonely_rev_y1": {"label": "Loneliness burden", "unit": "0-10", "min": 0, "max": 10},
    "belonging_y1": {"label": "Sense of belonging", "unit": "0-10", "min": 0, "max": 10},
    "close_to_y1": {"label": "One close confidant", "unit": "0/1", "min": 0, "max": 1},
    "people_help_y1": {"label": "People to count on in trouble", "unit": "0-10", "min": 0, "max": 10},
    "life_purpose_y1": {"label": "Understands life purpose", "unit": "0-10", "min": 0, "max": 10},
    "hope_future_y1": {"label": "Hope for the future", "unit": "0-10", "min": 0, "max": 10},
    "peace_y1": {"label": "Inner peace with thoughts", "unit": "1-4", "min": 1, "max": 4},
    "forgive_y1": {"label": "Forgiveness frequency", "unit": "1-4", "min": 1, "max": 4},
    "grateful_y1": {"label": "Gratitude", "unit": "0-10", "min": 0, "max": 10},
    "expenses_secure_y1": {"label": "Monthly expense security", "unit": "0-10", "min": 0, "max": 10},
    "days_exercise_y1": {"label": "Exercise days per week", "unit": "0-7", "min": 0, "max": 7},
    "abused_child_y1": {"label": "Childhood abuse history", "unit": "0/1", "min": 0, "max": 1},
    "outsider_child_y1": {"label": "Felt outsider in family", "unit": "0/1", "min": 0, "max": 1},
    "emotional_stability_y1": {"label": "Emotional stability (TIPI)", "unit": "1-7", "min": 1, "max": 7},
    "life_balance_y1": {"label": "Life balance", "unit": "1-4", "min": 1, "max": 4},
    "discriminated_sev_y1": {"label": "Perceived discrimination", "unit": "0-3", "min": 0, "max": 3},
}

_STATE: dict[str, Any] = {}


def _load_artifacts() -> None:
    if _STATE.get("loaded"):
        return
    onset_p = MODEL_DIR / "anamnesis_onset.joblib"
    rec_p = MODEL_DIR / "anamnesis_recovery.joblib"
    if not onset_p.exists() or not rec_p.exists():
        raise RuntimeError(f"Model artifacts missing in {MODEL_DIR}. Run `python train.py` first.")
    _STATE["onset"] = joblib.load(onset_p)
    _STATE["recovery"] = joblib.load(rec_p)
    _STATE["metadata"] = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    _STATE["atlas"] = json.loads(ATLAS_PATH.read_text(encoding="utf-8")) if ATLAS_PATH.exists() else {"countries": []}
    _STATE["loaded"] = True


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(
    title="ANAMNESIS — Longitudinal Human Trajectory API",
    description=(
        "Observational longitudinal research API trained on the Global Flourishing Study "
        "(Waves 1 & 2, CC BY 4.0). Not a clinical diagnostic or medical advice tool."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class TrajectoryInput(BaseModel):
    age: float = Field(35, ge=18, le=99)
    country_code: int = Field(22, ge=1, le=25)
    phq4_y1: float = Field(2.0, ge=0, le=12)
    mental_health_y1: float = Field(7.0, ge=0, le=10)
    suffering_sev_y1: float = Field(1.0, ge=0, le=3)
    bodily_pain_sev_y1: float = Field(1.0, ge=0, le=3)
    lonely_rev_y1: float = Field(3.0, ge=0, le=10)
    belonging_y1: float = Field(7.0, ge=0, le=10)
    close_to_y1: float = Field(1.0, ge=0, le=1)
    people_help_y1: float = Field(8.0, ge=0, le=10)
    life_purpose_y1: float = Field(7.0, ge=0, le=10)
    hope_future_y1: float = Field(8.0, ge=0, le=10)
    peace_y1: float = Field(3.0, ge=1, le=4)
    forgive_y1: float = Field(3.0, ge=1, le=4)
    grateful_y1: float = Field(8.0, ge=0, le=10)
    expenses_secure_y1: float = Field(6.0, ge=0, le=10)
    days_exercise_y1: float = Field(3.0, ge=0, le=7)
    abused_child_y1: float | None = Field(0.0, ge=0, le=1)
    outsider_child_y1: float | None = Field(0.0, ge=0, le=1)
    emotional_stability_y1: float = Field(4.5, ge=1, le=7)
    life_balance_y1: float = Field(3.0, ge=1, le=4)
    discriminated_sev_y1: float = Field(0.0, ge=0, le=3)
    task: Literal["auto", "onset", "recovery"] = "auto"


class BatchRequest(BaseModel):
    records: list[TrajectoryInput] = Field(..., min_length=1, max_length=500)


class CounterfactualRequest(BaseModel):
    baseline: TrajectoryInput
    lever_deltas: dict[str, float] = Field(
        default_factory=lambda: {
            "belonging_y1": 2.0,
            "life_purpose_y1": 2.0,
            "days_exercise_y1": 2.0,
            "lonely_rev_y1": -2.0,
        }
    )


def _select_task(payload: TrajectoryInput) -> str:
    if payload.task in {"onset", "recovery"}:
        return payload.task
    return "recovery" if payload.phq4_y1 >= 6.0 else "onset"


def _score_one(payload: TrajectoryInput) -> dict[str, Any]:
    _load_artifacts()
    task = _select_task(payload)
    bundle = _STATE[task]
    features: list[str] = bundle["feature_names"]
    raw_dict = payload.model_dump()
    row = {
        f: (float("nan") if raw_dict.get(f) is None else float(raw_dict[f]))
        for f in features
    }
    X = pd.DataFrame([row], columns=features)
    if bundle.get("categorical_country"):
        cats = bundle.get("country_categories", list(range(1, 26)))
        for col in features:
            if col == "country_code":
                X[col] = pd.Categorical([int(row[col])], categories=cats)
            else:
                X[col] = X[col].astype("float32")
    else:
        X = X.astype("float32")
    raw_prob = float(bundle["model"].predict_proba(X)[0, 1])
    cal_prob = float(bundle["calibrator"].transform(np.array([raw_prob]))[0])
    conf = bundle["conformal"].predict_set_label(cal_prob)

    # Exact native TreeSHAP log-odds contributions
    contribs, bias = tree_shap_contributions(bundle["model"], X, features)
    shap_row = contribs[0]
    additivity_err = abs(float(shap_row.sum() + bias) - math.log(max(1e-6, min(1 - 1e-6, raw_prob)) / (1 - max(1e-6, min(1 - 1e-6, raw_prob)))))

    drivers = sorted(
        [
            {
                "feature": f,
                "label": FEATURE_META.get(f, {}).get("label", f),
                "value": None if math.isnan(row[f]) else round(row[f], 2),
                "shap_log_odds": round(float(v), 4),
                "direction": "increases_probability" if v >= 0 else "decreases_probability",
            }
            for f, v in zip(features, shap_row)
        ],
        key=lambda d: -abs(d["shap_log_odds"]),
    )

    tau = float(bundle["decision_threshold"])
    if task == "onset":
        interpretation = (
            "Estimated 12-month probability of transitioning into moderate-to-severe "
            "psychological distress (PHQ-4 >= 6) from a non-distressed baseline."
        )
        flagged = cal_prob >= tau
    else:
        interpretation = (
            "Estimated 12-month probability of recovering below the distress threshold "
            "(PHQ-4 < 6) from a distressed baseline."
        )
        flagged = cal_prob < tau

    return {
        "task": task,
        "model_architecture": bundle["model_name"],
        "calibration_method": bundle["calibration_method"],
        "probability_raw": round(raw_prob, 4),
        "probability_calibrated": round(cal_prob, 4),
        "decision_threshold": tau,
        "priority_review_flag": bool(flagged),
        "conformal": conf,
        "top_drivers": drivers[:10],
        "shap_base_log_odds": round(bias, 4),
        "shap_additivity_error": round(additivity_err, 6),
        "interpretation": interpretation,
        "disclaimer": (
            "Statistical association from observational survey data (GFS Waves 1 & 2, CC BY 4.0). "
            "Not a medical diagnosis, clinical prognosis, or causal guarantee."
        ),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    _load_artifacts()
    return {
        "status": "HEALTHY",
        "service": "anamnesis-trajectory-api",
        "version": "1.0.0",
        "models_loaded": ["onset", "recovery"],
        "onset_architecture": _STATE["onset"]["model_name"],
        "recovery_architecture": _STATE["recovery"]["model_name"],
        "onset_threshold": _STATE["onset"]["decision_threshold"],
        "recovery_threshold": _STATE["recovery"]["decision_threshold"],
        "stateless_privacy": True,
    }


@app.get("/atlas")
def atlas() -> dict[str, Any]:
    _load_artifacts()
    return _STATE["atlas"]


@app.get("/model-card")
def model_card() -> dict[str, Any]:
    _load_artifacts()
    return _STATE["metadata"]


@app.post("/predict")
def predict(payload: TrajectoryInput) -> dict[str, Any]:
    return _score_one(payload)


@app.post("/counterfactual")
def counterfactual(req: CounterfactualRequest) -> dict[str, Any]:
    base_res = _score_one(req.baseline)
    mod_dict = req.baseline.model_dump()
    applied: dict[str, dict[str, float]] = {}
    for feat, delta in req.lever_deltas.items():
        if feat not in FEATURE_META or feat == "country_code":
            continue
        meta = FEATURE_META[feat]
        old_val = mod_dict.get(feat)
        if old_val is None:
            continue
        new_val = max(meta["min"], min(meta["max"], float(old_val) + float(delta)))
        mod_dict[feat] = round(new_val, 2)
        applied[feat] = {"from": round(float(old_val), 2), "to": round(new_val, 2), "delta": round(new_val - float(old_val), 2)}
    mod_dict["task"] = base_res["task"]
    cf_res = _score_one(TrajectoryInput(**mod_dict))
    prob_delta = round(cf_res["probability_calibrated"] - base_res["probability_calibrated"], 4)
    return {
        "task": base_res["task"],
        "baseline_probability": base_res["probability_calibrated"],
        "counterfactual_probability": cf_res["probability_calibrated"],
        "probability_delta": prob_delta,
        "probability_delta_pp": round(prob_delta * 100.0, 2),
        "applied_levers": applied,
        "baseline_conformal": base_res["conformal"],
        "counterfactual_conformal": cf_res["conformal"],
        "caveat": "Model perturbation reflects observational correlations, not guaranteed causal intervention outcomes.",
    }


@app.post("/predict/batch")
def predict_batch(req: BatchRequest) -> dict[str, Any]:
    if len(req.records) > 500:
        raise HTTPException(status_code=400, detail="Batch size exceeds 500 records.")
    results = [_score_one(rec) for rec in req.records]
    return {"count": len(results), "predictions": results}


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=EDITORIAL_HTML)


EDITORIAL_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ANAMNESIS · Longitudinal Human Trajectory Observatory</title>
  <style>
    :root {
      --bg: #faf9f6;
      --surface: #ffffff;
      --surface-alt: #f2efe9;
      --ink: #14212b;
      --muted: #55626d;
      --line: #e2ddd5;
      --risk: #b84a39;
      --teal: #1f6e6c;
      --ochre: #b57c1f;
      --steel: #314e6e;
      --serif: Georgia, "Times New Roman", serif;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--sans);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }
    .wrap { max-width: 1180px; margin: 0 auto; padding: 26px 24px 72px; }
    header {
      border-bottom: 1px solid var(--line);
      padding-bottom: 18px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }
    .brand { display: flex; flex-direction: column; gap: 2px; }
    .eyebrow {
      font-size: 11px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--muted);
      font-weight: 600;
    }
    .logo {
      font-family: var(--serif);
      font-size: 28px;
      font-weight: 400;
      letter-spacing: 0.02em;
      color: var(--ink);
      cursor: pointer;
    }
    .nav { display: flex; gap: 6px; flex-wrap: nowrap; flex: none; }
    @media (max-width: 680px) { .nav { flex-wrap: wrap; } }
    .tab-btn {
      border: 1px solid var(--line);
      background: var(--surface);
      color: var(--ink);
      padding: 8px 15px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.15s ease;
      white-space: nowrap;
    }
    .tab-btn:hover { border-color: var(--ink); }
    .tab-btn.active { background: var(--ink); color: #fff; border-color: var(--ink); }
    .panel { display: none; animation: fadeIn 0.2s ease; }
    .panel.active { display: block; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(3px); } to { opacity: 1; transform: translateY(0); } }

    /* Hero / Overview */
    .hero { padding: 44px 0 28px; max-width: 900px; }
    .hero h1 {
      font-family: var(--serif);
      font-size: clamp(32px, 4.8vw, 52px);
      font-weight: 400;
      line-height: 1.1;
      letter-spacing: -0.02em;
      margin: 12px 0 18px;
    }
    .hero h1 em { font-style: italic; color: var(--risk); }
    .hero p.lede {
      font-size: 17px;
      color: var(--muted);
      max-width: 720px;
      margin: 0 0 26px;
    }
    .cta-row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }
    .btn-primary {
      background: var(--ink);
      color: #fff;
      border: none;
      padding: 12px 22px;
      border-radius: 8px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-secondary {
      background: var(--surface);
      color: var(--ink);
      border: 1px solid var(--line);
      padding: 11px 20px;
      border-radius: 8px;
      font-size: 14px;
      font-weight: 500;
      cursor: pointer;
    }
    .btn-primary:hover, .btn-secondary:hover { opacity: 0.9; }

    .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin: 22px 0 30px; }
    .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 16px 0 28px; }
    .grid-2 { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 24px; align-items: start; }
    @media (max-width: 960px) { .grid-3, .grid-4, .grid-2 { grid-template-columns: 1fr; } }

    .insight-card {
      background: var(--surface);
      border: 1px solid var(--line);
      border-top: 3px solid var(--ink);
      border-radius: 10px;
      padding: 22px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .insight-card.risk { border-top-color: var(--risk); }
    .insight-card.teal { border-top-color: var(--teal); }
    .insight-card.ochre { border-top-color: var(--ochre); }
    .insight-num {
      font-family: var(--serif);
      font-size: 38px;
      line-height: 1.05;
      font-variant-numeric: tabular-nums;
      letter-spacing: -0.02em;
    }
    .insight-card h3 { font-size: 14.5px; font-weight: 700; margin: 2px 0 0; }
    .insight-card p { font-size: 13.5px; color: var(--muted); margin: 0; }

    .card {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 22px;
    }
    .card h2 {
      font-family: var(--serif);
      font-size: 22px;
      font-weight: 400;
      margin: 0 0 6px;
    }
    .card .desc { font-size: 13px; color: var(--muted); margin: 0 0 16px; }

    .usecase {
      background: var(--surface-alt);
      border-radius: 8px;
      padding: 16px;
      font-size: 13px;
    }
    .usecase strong { display: block; margin-bottom: 4px; color: var(--ink); }
    .usecase span { color: var(--muted); font-size: 12.5px; }

    .notice {
      margin: 18px 0 22px;
      padding: 12px 16px;
      background: var(--surface-alt);
      border-left: 3px solid var(--steel);
      font-size: 12.5px;
      color: var(--ink);
      border-radius: 0 6px 6px 0;
    }

    /* Story preset pills */
    .story-strip { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
    .story-pill {
      border: 1px solid var(--line);
      background: var(--bg);
      color: var(--ink);
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 12px;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .story-pill:hover { border-color: var(--steel); background: #fff; }
    .controls-top { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 18px; }
    select {
      font-family: var(--sans);
      font-size: 13px;
      padding: 9px 12px;
      border-radius: 6px;
      border: 1px solid var(--line);
      background: var(--bg);
      color: var(--ink);
    }
    .slider-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 13px 18px; }
    @media (max-width: 600px) { .slider-grid { grid-template-columns: 1fr; } }
    .field label {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--ink);
      font-weight: 500;
      margin-bottom: 3px;
    }
    .field label span.val { font-variant-numeric: tabular-nums; color: var(--steel); font-weight: 700; }
    input[type="range"] { width: 100%; accent-color: var(--steel); cursor: pointer; }
    .toggle-row { display: flex; gap: 16px; margin-top: 14px; flex-wrap: wrap; font-size: 12.5px; }
    .toggle-row label { display: flex; align-items: center; gap: 6px; cursor: pointer; color: var(--muted); }

    .kpi-hero { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin: 6px 0 4px; }
    .prob-num {
      font-family: var(--serif);
      font-size: 56px;
      line-height: 1;
      font-variant-numeric: tabular-nums;
      letter-spacing: -0.02em;
    }
    .plain-sentence {
      font-size: 14.5px;
      color: var(--ink);
      background: var(--bg);
      border-left: 3px solid var(--line);
      padding: 10px 14px;
      border-radius: 0 6px 6px 0;
      margin: 12px 0;
    }
    .badge {
      display: inline-block;
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
    }
    .b-low { background: #e3f0ef; color: var(--teal); }
    .b-high { background: #f8e4e0; color: var(--risk); }
    .b-abstain { background: #f6ecd8; color: var(--ochre); }
    .bar-bg { height: 10px; background: var(--surface-alt); border-radius: 999px; overflow: hidden; margin: 10px 0 6px; }
    .bar-fill { height: 100%; border-radius: 999px; transition: width 0.25s ease; }

    .shap-list { margin-top: 10px; }
    .shap-row {
      display: grid;
      grid-template-columns: 175px 1fr 56px;
      gap: 10px;
      align-items: center;
      font-size: 12px;
      padding: 5px 0;
      border-bottom: 1px dashed #ece8e0;
    }
    .shap-bar-wrap { position: relative; height: 12px; background: var(--surface-alt); border-radius: 4px; }
    .shap-bar-wrap .center { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: #bfb8ac; }
    .shap-bar { position: absolute; top: 2px; bottom: 2px; border-radius: 3px; }
    .num { font-variant-numeric: tabular-nums; text-align: right; }

    .cf-box {
      margin-top: 18px;
      padding: 14px 16px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--bg);
    }
    .cf-btns { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
    .cf-chip {
      background: var(--surface);
      border: 1px solid var(--teal);
      color: var(--teal);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .cf-chip:hover { background: var(--teal); color: #fff; }
    .cf-delta { font-family: var(--serif); font-size: 26px; font-variant-numeric: tabular-nums; }

    details.tech { margin-top: 14px; font-size: 12px; color: var(--muted); }
    details.tech summary { cursor: pointer; font-weight: 600; color: var(--steel); }
    details.tech div { margin-top: 6px; padding: 10px; background: var(--bg); border-radius: 6px; }

    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { padding: 9px 8px; border-bottom: 1px solid var(--line); text-align: left; }
    th { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); cursor: pointer; }
    td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
    tr.clickable:hover { background: var(--surface-alt); cursor: pointer; }

    .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }
    .mini-kpi {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      min-height: 92px;
    }
    .mini-kpi .lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); }
    .mini-kpi .big { font-family: var(--serif); font-size: 30px; margin-top: 6px; font-variant-numeric: tabular-nums; }

    .svg-atlas-wrap { margin: 8px 0 22px; overflow-x: auto; }
    .svg-atlas-wrap svg { display: block; width: 100%; max-width: 1080px; height: auto; }

    footer {
      margin-top: 44px;
      padding-top: 16px;
      border-top: 1px solid var(--line);
      font-size: 11.5px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 12px;
    }
    a { color: var(--steel); }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="eyebrow">Systems Intelligence · Global Flourishing Study (23 Countries)</div>
      <div class="logo" onclick="showTab('overview', document.getElementById('nav-overview'))">ANAMNESIS</div>
    </div>
    <nav class="nav" role="tablist">
      <button id="nav-overview" class="tab-btn active" onclick="showTab('overview', this)">Overview</button>
      <button id="nav-mirror" class="tab-btn" onclick="showTab('mirror', this)">The Mirror</button>
      <button id="nav-atlas" class="tab-btn" onclick="showTab('atlas', this)">Global Atlas</button>
      <button id="nav-evidence" class="tab-btn" onclick="showTab('evidence', this)">Evidence &amp; Model Card</button>
    </nav>
  </header>

  <!-- TAB 0: OVERVIEW / STORY LANDING -->
  <section id="tab-overview" class="panel active">
    <div class="hero">
      <div class="eyebrow">Built on Harvard &amp; Gallup data · 207,919 real people · 23 countries · 100% free &amp; private</div>
      <h1>See the warning signs of distress <em>a year early</em> — and know when to trust AI.</h1>
      <p class="lede">
        Most people only notice anxiety or depression after it turns into a crisis.
        <strong>ANAMNESIS</strong> uses real one-year follow-up stories from <strong>23 countries</strong> to
        show three simple things: <strong>what in everyday life comes before distress</strong>,
        <strong>when AI should stay quiet instead of guessing</strong>, and
        <strong>why one AI does not work the same in every country</strong>.
      </p>
      <div class="cta-row">
        <button class="btn-primary" onclick="showTab('mirror', document.getElementById('nav-mirror'))">Try it yourself &rarr;</button>
        <button class="btn-secondary" onclick="showTab('atlas', document.getElementById('nav-atlas'))">Compare 23 countries</button>
        <button class="btn-secondary" onclick="showTab('evidence', document.getElementById('nav-evidence'))">For engineers &amp; reviewers</button>
      </div>
    </div>

    <div class="grid-3">
      <div class="insight-card risk">
        <div class="eyebrow">Takeaway 1 · Everyday life comes first</div>
        <div class="insight-num" style="color:var(--risk);">78% <span style="font-size:20px; color:var(--muted);">vs 71%</span></div>
        <h3>Life predicts distress better than mood alone</h3>
        <p>Even <strong>without</strong> asking about sadness or worry today, loneliness, money stress, pain, and childhood predict next year’s distress better than a standard mood check alone.</p>
      </div>
      <div class="insight-card ochre">
        <div class="eyebrow">Takeaway 2 · Honest AI</div>
        <div class="insight-num" style="color:var(--ochre);">2 in 3</div>
        <h3>AI stays silent when life is unpredictable</h3>
        <p>Healing depends on real-life events no survey sees. Instead of pretending to be sure, this tool <strong>abstains on 67% of recovery cases</strong> and asks for human judgment.</p>
      </div>
      <div class="insight-card teal">
        <div class="eyebrow">Takeaway 3 · Culture matters</div>
        <div class="insight-num" style="color:var(--teal);">83% <span style="font-size:20px; color:var(--muted);">vs 53%</span></div>
        <h3>One “global AI” misses half the world</h3>
        <p>A model trained on other nations reads the <strong>UK (83%)</strong> and <strong>US (82%)</strong> well — but is barely better than a coin flip in <strong>Nigeria (53%)</strong> and <strong>India (57%)</strong>.</p>
      </div>
    </div>

    <div class="card" style="margin-bottom:24px;">
      <h2>What this actually adds (in plain words)</h2>
      <p class="desc">Reports explain the past. Quick quizzes check today. This gives you an open, honest look one year ahead.</p>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>What already exists</th>
              <th>What it does</th>
              <th>What ANAMNESIS adds</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Research reports</strong> (Harvard / <em>Nature</em>)</td>
              <td>Publish averages and findings in PDFs</td>
              <td>Turns the same real data into a live, interactive tool anyone can try in seconds</td>
            </tr>
            <tr>
              <td><strong>Short mental-health quizzes</strong></td>
              <td>Tell you how you feel <em>right now</em></td>
              <td>Looks <strong>12 months ahead</strong> using everyday life factors — not just today’s mood</td>
            </tr>
            <tr>
              <td><strong>Paid workplace wellness apps</strong></td>
              <td>Offer private chats &amp; hidden risk scores</td>
              <td>100% open, saves <strong>zero</strong> personal data, admits uncertainty, and checks fairness across 23 nations</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="grid-4">
      <div class="usecase">
        <strong>For Public Health</strong>
        <span>Shows why reducing loneliness, pain, and money stress early beats waiting for emergencies.</span>
      </div>
      <div class="usecase">
        <strong>For Universities</strong>
        <span>Highlights why young adults (18–29) report lower life satisfaction than elders (60+) in 14 of 23 countries.</span>
      </div>
      <div class="usecase">
        <strong>For Workplaces</strong>
        <span>A clear, tested blueprint for spotting burnout risks early without spying on employees.</span>
      </div>
      <div class="usecase">
        <strong>For AI Builders</strong>
        <span>Real proof that AI must say “I’m not sure” and be re-checked in every country before real use.</span>
      </div>
    </div>

    <div class="notice">
      <strong>Privacy &amp; safety note:</strong> Nothing you click or adjust is saved. This is a learning and research tool, <strong>not a medical diagnosis</strong>.
      If you or someone you know needs support right now, visit <a href="https://findahelpline.com/" target="_blank" rel="noopener">findahelpline.com</a> for free, confidential help.
    </div>
  </section>

  <!-- TAB 1: THE MIRROR -->
  <section id="tab-mirror" class="panel">
    <div class="notice" style="margin-top:20px;">
      <strong>3 quick steps:</strong> 1) Pick an example story or country &nbsp;·&nbsp; 2) Move any slider &nbsp;·&nbsp; 3) See the estimated 1-year outlook on the right.
      Nothing is saved. Not medical advice — confidential help at <a href="https://findahelpline.com/" target="_blank" rel="noopener">findahelpline.com</a>.
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Step 1 &amp; 2 · Describe a life today</h2>
        <p class="desc">Click a real example or choose any country’s typical person below, then slide to explore.</p>
        <div class="story-strip">
          <button class="story-pill" onclick="applyStory('us_youth')">22 · Unmoored in the US</button>
          <button class="story-pill" onclick="applyStory('spain_mid')">47 · Spain median</button>
          <button class="story-pill" onclick="applyStory('brazil_adv')">28 · Adversity in Brazil</button>
          <button class="story-pill" onclick="applyStory('japan_rec')">34 · Recovery path in Japan</button>
        </div>
        <div class="controls-top">
          <select id="country-select" onchange="loadCountryPreset(this.value)"></select>
          <select id="task-select" onchange="runScore()">
            <option value="auto">Auto cohort (PHQ-4 &ge; 6 &rarr; Recovery)</option>
            <option value="onset">Cohort A: Distress Onset (Y1 &lt; 6)</option>
            <option value="recovery">Cohort B: Recovery (Y1 &ge; 6)</option>
          </select>
        </div>

        <div class="slider-grid" id="sliders"></div>
        <div class="toggle-row">
          <label><input type="checkbox" id="abused_child_y1" onchange="runScore()" /> Childhood physical/sexual abuse</label>
          <label><input type="checkbox" id="outsider_child_y1" onchange="runScore()" /> Felt outsider in family</label>
          <label><input type="checkbox" id="close_to_y1" checked onchange="runScore()" /> Has one close confidant</label>
        </div>
      </div>

      <div class="card">
        <div class="eyebrow" id="res-task-label">LOADING…</div>
        <div class="kpi-hero">
          <div class="prob-num" id="res-prob">—</div>
          <span class="badge b-abstain" id="res-tier">—</span>
        </div>
        <div class="bar-bg"><div class="bar-fill" id="res-bar" style="width:0%; background: var(--steel);"></div></div>
        <div class="plain-sentence" id="res-plain">Adjust baseline sliders to evaluate a calibrated 12-month trajectory.</div>

        <h3 style="font-family:var(--serif); font-size:17px; font-weight:400; margin:18px 0 4px;">Step 3 · What matters most in this estimate?</h3>
        <p class="desc" style="margin-bottom:8px;">Red bars increase distress risk (or slow recovery); green bars help protect.</p>
        <div class="shap-list" id="shap-list"></div>

        <div class="cf-box">
          <div class="eyebrow" style="margin:0;">“What if…” observational stress-test</div>
          <div style="font-size:12px; color:var(--muted);">Test one change at a time inside the trained model (correlation, not guaranteed cause):</div>
          <div class="cf-btns">
            <button class="cf-chip" onclick="runCounterfactual({lonely_rev_y1:-3})">Less loneliness (-3)</button>
            <button class="cf-chip" onclick="runCounterfactual({expenses_secure_y1:3})">Financial breathing room (+3)</button>
            <button class="cf-chip" onclick="runCounterfactual({days_exercise_y1:3, life_balance_y1:1})">Movement &amp; balance</button>
            <button class="cf-chip" onclick="runCounterfactual({belonging_y1:2, life_purpose_y1:2, lonely_rev_y1:-2})">Combined anchors</button>
          </div>
          <div id="cf-result" style="margin-top:10px; font-size:12.5px; color:var(--muted);">
            Choose a scenario above to compare baseline vs. perturbed trajectory.
          </div>
        </div>

        <details class="tech">
          <summary>Technical &amp; audit details (model, τ*, conformal set)</summary>
          <div id="res-meta"></div>
        </details>
      </div>
    </div>
  </section>

  <!-- TAB 2: GLOBAL ATLAS -->
  <section id="tab-atlas" class="panel">
    <div class="card" style="margin-top:20px;">
      <h2>Where youth trail elders — and where global AI breaks</h2>
      <p class="desc">In 14 of 23 countries, ages 18–29 report lower life satisfaction than ages 60+ (weighted Year 1). Click any row in the chart or table to open that country in <strong>The Mirror</strong>.</p>
      <div class="svg-atlas-wrap" id="atlas-svg-host"></div>

      <h3 style="font-family:var(--serif); font-size:19px; font-weight:400; margin:16px 0 8px;">Full 23-country table (click column headers to sort)</h3>
      <div style="overflow-x:auto;">
        <table id="atlas-table">
          <thead>
            <tr>
              <th onclick="sortAtlas('country')">Country</th>
              <th class="num" onclick="sortAtlas('n_panel')">Panel N</th>
              <th class="num" onclick="sortAtlas('onset_rate')">Onset %</th>
              <th class="num" onclick="sortAtlas('recovery_rate')">Recovery %</th>
              <th class="num" onclick="sortAtlas('youth_vs_older_gap')">Youth–Elder Gap</th>
              <th class="num" onclick="sortAtlas('loneliness_y1_mean')">Loneliness</th>
              <th class="num" onclick="sortAtlas('purpose_y1_mean')">Purpose</th>
              <th class="num" onclick="sortAtlas('abused_child_rate')">Abuse %</th>
              <th class="num" onclick="sortAtlas('loco_onset_auc')">Unseen Onset AUC</th>
              <th class="num" onclick="sortAtlas('loco_recovery_auc')">Unseen Recov. AUC</th>
            </tr>
          </thead>
          <tbody id="atlas-body"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 3: EVIDENCE & MODEL CARD -->
  <section id="tab-evidence" class="panel">
    <div class="metrics-grid" id="evidence-kpis" style="margin-top:20px;"></div>
    <div class="card" style="margin-bottom:20px;">
      <h2>Cohort Screening Impact Calculator (for Universities, Employers &amp; Public Health)</h2>
      <p class="desc">Estimated from real 12-month follow-ups of 19,951 adults. Slide your group size to see how many emerging distress cases are caught early &mdash; <strong>and</strong> how many false alarms your team should plan for.</p>
      <div class="field" style="max-width:420px; margin-bottom:14px;">
        <label>Group size (adults not currently distressed) <span class="val" id="v_cohort_size">10,000</span></label>
        <input type="range" id="cohort_size" min="1000" max="100000" step="1000" value="10000" oninput="renderROICalc()" />
      </div>
      <div class="metrics-grid" id="roi-kpis" style="margin-bottom:8px;"></div>
      <details style="font-size:12px; color:var(--muted); margin-top:6px;">
        <summary style="cursor:pointer;">Technical details for ML reviewers</summary>
        <p style="margin-top:6px; line-height:1.5;">Scaled proportionally from the untouched held-out test set confusion matrix for the <strong>Onset</strong> cohort (<code>N = 19,951</code>, <code>TP = 1,953</code>, <code>FP = 5,090</code>, <code>FN = 603</code>, <code>TN = 12,305</code>) at optimal threshold <code>&tau;* = 0.135</code>, assuming a missed distress case costs 5&times; more than a gentle check-in (<code>C_FN = 5</code>, <code>C_FP = 1</code>). Because annual onset is ~12.8%, roughly 72% of alerts are false alarms &mdash; outputs fit low-cost supportive outreach only, never punitive or clinical decisions.</p>
      </details>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Validation Benchmark &amp; Ablation</h2>
        <p class="desc">Strict anti-leakage baseline (_Y1 only). Compare symptom-only baseline vs. structural-only (zero PHQ/GAD/MH) vs. serving 22-feature model vs. 76-feature research ceiling.</p>
        <div id="benchmark-tables"></div>
      </div>
      <div class="card">
        <h2>Calibration, Conformal &amp; Honest Limitations</h2>
        <p class="desc">Every calibrator, split-conformal quantile (&alpha;=0.10), and threshold is fit strictly on validation data and evaluated once on untouched held-out test records.</p>
        <div id="limits-content" style="font-size:13px; color:var(--ink); line-height:1.65;"></div>
      </div>
    </div>
  </section>

  <footer>
    <span>Data: Harvard Human Flourishing Program · Baylor · Gallup · COS — <a href="https://doi.org/10.17605/OSF.IO/3JTZ8" target="_blank" rel="noopener">DOI 10.17605/OSF.IO/3JTZ8</a> (CC BY 4.0)</span>
    <span>ANAMNESIS v1.0 · Stateless API: <a href="/docs">/docs</a> · <a href="/model-card">/model-card</a> · <a href="https://github.com/cssaritama/anamnesis" target="_blank" rel="noopener">GitHub</a></span>
  </footer>
</div>

<script>
const SLIDER_DEFS = [
  { key: 'age', label: 'Age (years)', min: 18, max: 90, step: 1, val: 30 },
  { key: 'phq4_y1', label: 'Recent distress (PHQ-4)', min: 0, max: 12, step: 1, val: 3 },
  { key: 'mental_health_y1', label: 'Self-rated mental health', min: 0, max: 10, step: 1, val: 7 },
  { key: 'suffering_sev_y1', label: 'Overall suffering (0–3)', min: 0, max: 3, step: 1, val: 1 },
  { key: 'lonely_rev_y1', label: 'Loneliness burden', min: 0, max: 10, step: 1, val: 4 },
  { key: 'belonging_y1', label: 'Sense of belonging', min: 0, max: 10, step: 1, val: 6 },
  { key: 'people_help_y1', label: 'Support in trouble', min: 0, max: 10, step: 1, val: 7 },
  { key: 'life_purpose_y1', label: 'Life purpose clarity', min: 0, max: 10, step: 1, val: 7 },
  { key: 'hope_future_y1', label: 'Hope for future', min: 0, max: 10, step: 1, val: 7 },
  { key: 'peace_y1', label: 'Inner peace (1–4)', min: 1, max: 4, step: 1, val: 3 },
  { key: 'forgive_y1', label: 'Forgiveness (1–4)', min: 1, max: 4, step: 1, val: 3 },
  { key: 'grateful_y1', label: 'Gratitude', min: 0, max: 10, step: 1, val: 7 },
  { key: 'expenses_secure_y1', label: 'Expense security', min: 0, max: 10, step: 1, val: 6 },
  { key: 'days_exercise_y1', label: 'Exercise days / wk', min: 0, max: 7, step: 1, val: 3 },
  { key: 'bodily_pain_sev_y1', label: 'Bodily pain (0–3)', min: 0, max: 3, step: 1, val: 1 },
  { key: 'emotional_stability_y1', label: 'Emotional stability (1–7)', min: 1, max: 7, step: 0.5, val: 4.5 },
  { key: 'life_balance_y1', label: 'Life balance (1–4)', min: 1, max: 4, step: 1, val: 3 },
  { key: 'discriminated_sev_y1', label: 'Discrimination (0–3)', min: 0, max: 3, step: 1, val: 0 },
];

const STORIES = {
  us_youth: { country_code: 22, age: 22, phq4_y1: 3, mental_health_y1: 6, suffering_sev_y1: 1, lonely_rev_y1: 8, belonging_y1: 3, close_to_y1: 0, people_help_y1: 4, life_purpose_y1: 3, hope_future_y1: 5, peace_y1: 2, forgive_y1: 2, grateful_y1: 5, expenses_secure_y1: 3, days_exercise_y1: 1, bodily_pain_sev_y1: 1, emotional_stability_y1: 3.0, life_balance_y1: 2, discriminated_sev_y1: 1, abused_child_y1: 0, outsider_child_y1: 1 },
  brazil_adv: { country_code: 3, age: 28, phq4_y1: 4, mental_health_y1: 6, suffering_sev_y1: 2, lonely_rev_y1: 6, belonging_y1: 5, close_to_y1: 1, people_help_y1: 6, life_purpose_y1: 7, hope_future_y1: 7, peace_y1: 2, forgive_y1: 2, grateful_y1: 7, expenses_secure_y1: 3, days_exercise_y1: 2, bodily_pain_sev_y1: 1, emotional_stability_y1: 3.5, life_balance_y1: 2, discriminated_sev_y1: 1, abused_child_y1: 1, outsider_child_y1: 1 },
  japan_rec: { country_code: 9, age: 34, phq4_y1: 7, mental_health_y1: 5, suffering_sev_y1: 2, lonely_rev_y1: 4, belonging_y1: 7, close_to_y1: 1, people_help_y1: 8, life_purpose_y1: 7, hope_future_y1: 7, peace_y1: 2, forgive_y1: 3, grateful_y1: 7, expenses_secure_y1: 6, days_exercise_y1: 4, bodily_pain_sev_y1: 1, emotional_stability_y1: 4.0, life_balance_y1: 2, discriminated_sev_y1: 0, abused_child_y1: 0, outsider_child_y1: 0 },
};

let ATLAS_DATA = [];
let META_DATA = null;
let SORT_KEY = 'youth_vs_older_gap';
let SORT_ASC = true;
let DEBOUNCE = null;

function buildSliders() {
  document.getElementById('sliders').innerHTML = SLIDER_DEFS.map(s => `
    <div class="field">
      <label>${s.label} <span class="val" id="v_${s.key}">${s.val}</span></label>
      <input type="range" id="${s.key}" min="${s.min}" max="${s.max}" step="${s.step}" value="${s.val}"
        oninput="document.getElementById('v_${s.key}').textContent=this.value; scheduleScore();" />
    </div>
  `).join('');
}

function setFormValues(d) {
  for (const s of SLIDER_DEFS) {
    if (d[s.key] !== undefined) {
      let val = Math.max(s.min, Math.min(s.max, Math.round(d[s.key] / s.step) * s.step));
      document.getElementById(s.key).value = val;
      document.getElementById('v_' + s.key).textContent = val;
    }
  }
  if (d.abused_child_y1 !== undefined) document.getElementById('abused_child_y1').checked = (d.abused_child_y1 || 0) >= 0.5;
  if (d.outsider_child_y1 !== undefined) document.getElementById('outsider_child_y1').checked = (d.outsider_child_y1 || 0) >= 0.5;
  if (d.close_to_y1 !== undefined) document.getElementById('close_to_y1').checked = (d.close_to_y1 ?? 1) >= 0.5;
}

function applyStory(key) {
  if (key === 'spain_mid') {
    document.getElementById('country-select').value = '17';
    loadCountryPreset(17);
    return;
  }
  const st = STORIES[key];
  if (!st) return;
  document.getElementById('country-select').value = String(st.country_code);
  document.getElementById('task-select').value = 'auto';
  setFormValues(st);
  runScore();
}

function openCountryInMirror(code) {
  document.getElementById('country-select').value = String(code);
  loadCountryPreset(code);
  showTab('mirror', document.getElementById('nav-mirror'));
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function getPayload() {
  const p = {
    country_code: parseInt(document.getElementById('country-select').value || '22', 10),
    task: document.getElementById('task-select').value,
    abused_child_y1: document.getElementById('abused_child_y1').checked ? 1 : 0,
    outsider_child_y1: document.getElementById('outsider_child_y1').checked ? 1 : 0,
    close_to_y1: document.getElementById('close_to_y1').checked ? 1 : 0,
  };
  for (const s of SLIDER_DEFS) p[s.key] = parseFloat(document.getElementById(s.key).value);
  return p;
}

function loadCountryPreset(code) {
  const c = ATLAS_DATA.find(r => String(r.country_code) === String(code));
  if (!c) return;
  setFormValues(c.preset_defaults || {});
  runScore();
}

function scheduleScore() {
  clearTimeout(DEBOUNCE);
  DEBOUNCE = setTimeout(runScore, 120);
}

async function runScore() {
  document.getElementById('cf-result').textContent = 'Choose a scenario above to compare baseline vs. perturbed trajectory.';
  const res = await fetch('/predict', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(getPayload())
  });
  const data = await res.json();
  const isOnset = data.task === 'onset';
  const pctNum = data.probability_calibrated * 100;
  const inTen = (data.probability_calibrated * 10).toFixed(1);
  const baseStr = isOnset ? '1.3 in 10 (12.8%)' : '4.6 in 10 (46.2%)';

  document.getElementById('res-task-label').textContent =
    isOnset ? '12-MONTH CHANCE OF ENTERING SERIOUS DISTRESS (ONSET)' : '12-MONTH CHANCE OF RECOVERING (RECOVERY)';
  const pEl = document.getElementById('res-prob');
  pEl.textContent = pctNum.toFixed(1) + '%';
  pEl.style.color = isOnset ? 'var(--risk)' : 'var(--teal)';

  const bar = document.getElementById('res-bar');
  bar.style.width = pctNum.toFixed(1) + '%';
  bar.style.background = isOnset ? 'var(--risk)' : 'var(--teal)';

  const t = data.conformal.certainty_tier;
  const badge = document.getElementById('res-tier');
  if (data.priority_review_flag) {
    badge.className = 'badge b-high';
    badge.textContent = isOnset ? 'ELEVATED vs τ* · REVIEW' : 'LOW RECOVERY vs τ* · SUPPORT';
  } else if (t === 'ABSTAIN_UNCERTAIN') {
    badge.className = 'badge b-abstain';
    badge.textContent = 'UNCERTAIN · HUMAN REVIEW';
  } else if (t === 'CONFIDENT_HIGH') {
    badge.className = 'badge ' + (isOnset ? 'b-high' : 'b-low');
    badge.textContent = isOnset ? 'HIGH RISK · SET {1}' : 'LIKELY RECOVERY · SET {1}';
  } else {
    badge.className = 'badge b-low';
    badge.textContent = isOnset ? 'BELOW τ* · SET {0}' : 'CONFORMAL SET {0}';
  }

  document.getElementById('res-plain').innerHTML = isOnset
    ? `Among 10 adults with this baseline profile, roughly <strong>${inTen}</strong> report moderate-to-severe distress a year later — compared with the global baseline of <strong>${baseStr}</strong>.`
    : `Among 10 distressed adults with this profile, roughly <strong>${inTen}</strong> recover below the threshold a year later — vs. the global average of <strong>${baseStr}</strong>. ${t === 'ABSTAIN_UNCERTAIN' ? '<strong>The model marks this case uncertain and defers to human review.</strong>' : ''}`;

  document.getElementById('res-meta').textContent =
    `Model: ${data.model_architecture} · Raw: ${(data.probability_raw*100).toFixed(1)}% → Calibrated (${data.calibration_method}): ${pctNum.toFixed(1)}% · ` +
    `Decision threshold τ* = ${data.decision_threshold} · 90% Conformal set: {${data.conformal.prediction_set.join(', ')}} · SHAP additivity error: ${data.shap_additivity_error}`;

  const maxAbs = Math.max(0.15, ...data.top_drivers.map(d => Math.abs(d.shap_log_odds)));
  document.getElementById('shap-list').innerHTML = data.top_drivers.slice(0, 8).map(d => {
    const v = d.shap_log_odds;
    const width = Math.min(48, (Math.abs(v) / maxAbs) * 48);
    const left = v >= 0 ? 50 : 50 - width;
    const color = v >= 0 ? (isOnset ? 'var(--risk)' : 'var(--teal)') : (isOnset ? 'var(--teal)' : 'var(--risk)');
    return `<div class="shap-row">
      <div title="${d.feature}">${d.label}</div>
      <div class="shap-bar-wrap"><div class="center"></div>
        <div class="shap-bar" style="left:${left}%; width:${width}%; background:${color};"></div>
      </div>
      <div class="num" style="color:${color}; font-weight:600;">${v >= 0 ? '+' : ''}${v.toFixed(2)}</div>
    </div>`;
  }).join('');
}

async function runCounterfactual(deltas) {
  const res = await fetch('/counterfactual', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ baseline: getPayload(), lever_deltas: deltas })
  });
  const d = await res.json();
  const sign = d.probability_delta_pp > 0 ? '+' : '';
  const good = (d.task === 'onset' && d.probability_delta_pp < 0) || (d.task === 'recovery' && d.probability_delta_pp > 0);
  const flatNote = Math.abs(d.probability_delta_pp) < 0.2 || !good
    ? ' Notice that single-lever perturbations in observational surveys can look flat or counter-intuitive (confounding / ceiling-response bias) — why this is <strong>not</strong> causal advice.'
    : '';
  document.getElementById('cf-result').innerHTML = `
    <div style="display:flex; align-items:baseline; gap:14px; flex-wrap:wrap;">
      <span class="cf-delta" style="color:${good ? 'var(--teal)' : 'var(--ochre)'};">${sign}${d.probability_delta_pp.toFixed(1)} pp</span>
      <span>${(d.baseline_probability*100).toFixed(1)}% &rarr; <strong>${(d.counterfactual_probability*100).toFixed(1)}%</strong> (${d.task})</span>
    </div>
    <div style="font-size:11.5px; margin-top:4px;">${d.caveat}${flatNote}</div>
  `;
}

function renderAtlasSVG() {
  const rows = [...ATLAS_DATA].filter(r => r.youth_vs_older_gap != null)
    .sort((a, b) => a.youth_vs_older_gap - b.youth_vs_older_gap);
  if (!rows.length) return;
  const W = 980, rowH = 24, padL = 148, padR = 90, padT = 36, padB = 34;
  const H = padT + rows.length * rowH + padB;
  const minX = 4.0, maxX = 8.6;
  const sx = v => padL + ((v - minX) / (maxX - minX)) * (W - padL - padR);

  let ticks = '';
  for (let v = 4; v <= 8.5; v += 1) {
    const x = sx(v);
    ticks += `<line x1="${x}" y1="${padT-6}" x2="${x}" y2="${H-padB}" stroke="#e6e2dc" stroke-dasharray="3 3" />`;
    ticks += `<text x="${x}" y="${H-12}" font-size="11" fill="#55626d" text-anchor="middle">${v}</text>`;
  }
  let body = '';
  rows.forEach((r, i) => {
    const y = padT + i * rowH + rowH / 2;
    const xY = sx(r.youth_life_sat_y1), xO = sx(r.older_life_sat_y1);
    const col = r.youth_vs_older_gap < 0 ? '#b84a39' : '#1f6e6c';
    const gTxt = (r.youth_vs_older_gap >= 0 ? '+' : '') + r.youth_vs_older_gap.toFixed(2);
    body += `<g style="cursor:pointer" onclick="openCountryInMirror(${r.country_code})">
      <rect x="0" y="${y - rowH/2}" width="${W}" height="${rowH}" fill="transparent" />
      <text x="${padL-10}" y="${y+4}" font-size="11.5" fill="#14212b" text-anchor="end">${r.country}</text>
      <line x1="${xY}" y1="${y}" x2="${xO}" y2="${y}" stroke="${col}" stroke-width="2.4" opacity="0.85" />
      <circle cx="${xO}" cy="${y}" r="4.5" fill="#314e6e" />
      <circle cx="${xY}" cy="${y}" r="4.5" fill="#b84a39" />
      <text x="${W-padR+12}" y="${y+4}" font-size="11" font-weight="700" fill="${col}">${gTxt}</text>
    </g>`;
  });
  const legend = `
    <circle cx="${padL}" cy="16" r="4.5" fill="#b84a39"/><text x="${padL+10}" y="20" font-size="11.5" fill="#14212b">Young adults (18–29)</text>
    <circle cx="${padL+165}" cy="16" r="4.5" fill="#314e6e"/><text x="${padL+175}" y="20" font-size="11.5" fill="#14212b">Older adults (60+)</text>
    <text x="${W-padR+12}" y="20" font-size="10.5" fill="#55626d" font-weight="600">GAP</text>
  `;
  document.getElementById('atlas-svg-host').innerHTML =
    `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Youth vs Older life satisfaction across 23 countries">${legend}${ticks}${body}</svg>`;
}

function fmtPct(v) { return v == null ? 'N/A' : (v * 100).toFixed(1) + '%'; }
function fmtNum(v, d=2) { return v == null ? 'N/A' : Number(v).toFixed(d); }

function renderAtlas() {
  const rows = [...ATLAS_DATA].sort((a, b) => {
    const va = a[SORT_KEY], vb = b[SORT_KEY];
    if (va == null) return 1; if (vb == null) return -1;
    if (typeof va === 'string') return SORT_ASC ? va.localeCompare(vb) : vb.localeCompare(va);
    return SORT_ASC ? va - vb : vb - va;
  });
  document.getElementById('atlas-body').innerHTML = rows.map(r => {
    const gc = (r.youth_vs_older_gap ?? 0) < 0 ? 'var(--risk)' : 'var(--teal)';
    return `<tr class="clickable" onclick="openCountryInMirror(${r.country_code})" title="Click to open ${r.country} in The Mirror">
      <td><strong>${r.country}</strong> <span style="color:var(--muted); font-size:11px;">${r.income_group}</span></td>
      <td class="num">${r.n_panel.toLocaleString()}</td>
      <td class="num">${fmtPct(r.onset_rate)}</td>
      <td class="num">${fmtPct(r.recovery_rate)}</td>
      <td class="num" style="color:${gc}; font-weight:700;">${r.youth_vs_older_gap >= 0 ? '+' : ''}${fmtNum(r.youth_vs_older_gap)}</td>
      <td class="num">${fmtNum(r.loneliness_y1_mean)}</td>
      <td class="num">${fmtNum(r.purpose_y1_mean)}</td>
      <td class="num">${fmtPct(r.abused_child_rate)}</td>
      <td class="num">${fmtNum(r.loco_onset_auc, 3)}</td>
      <td class="num">${fmtNum(r.loco_recovery_auc, 3)}</td>
    </tr>`;
  }).join('');
}

function sortAtlas(key) {
  if (SORT_KEY === key) SORT_ASC = !SORT_ASC;
  else { SORT_KEY = key; SORT_ASC = (key === 'country' || key === 'youth_vs_older_gap'); }
  renderAtlas();
}

function renderROICalc() {
  if (!META_DATA || !META_DATA.tasks) return;
  const n = parseInt(document.getElementById('cohort_size').value || '10000', 10);
  document.getElementById('v_cohort_size').textContent = n.toLocaleString();
  const on = META_DATA.tasks.onset;
  const c = on.test_confusion;
  const testN = on.split_counts.test;
  const scale = n / testN;
  const tp = Math.round(c.tp * scale);
  const fp = Math.round(c.fp * scale);
  const fn = Math.round(c.fn * scale);
  const savePct = ((c.cost_per_1k_default_050 - c.cost_per_1k_optimal) / c.cost_per_1k_default_050 * 100).toFixed(1);
  document.getElementById('roi-kpis').innerHTML = [
    ['Early Cases Caught (TP)', tp.toLocaleString()],
    ['False Alarms to Manage (FP)', fp.toLocaleString()],
    ['Missed Cases (FN)', fn.toLocaleString()],
    ['Cost Change vs. Default 0.50', '-' + savePct + '%'],
  ].map(([l, v]) => `<div class="mini-kpi" style="background:var(--bg);"><div class="lbl">${l}</div><div class="big">${v}</div></div>`).join('');
}

function renderEvidence(meta) {
  if (!meta || !meta.tasks) return;
  META_DATA = meta;
  renderROICalc();
  const on = meta.tasks.onset, rc = meta.tasks.recovery;
  document.getElementById('evidence-kpis').innerHTML = [
    ['Onset Test ROC-AUC', on.test_metrics_calibrated.roc_auc.toFixed(4)],
    ['Recovery Test ROC-AUC', rc.test_metrics_calibrated.roc_auc.toFixed(4)],
    ['Onset Conformal Coverage', (on.conformal_test.empirical_coverage * 100).toFixed(1) + '%'],
    ['Recovery Conformal Coverage', (rc.conformal_test.empirical_coverage * 100).toFixed(1) + '%'],
  ].map(([l, v]) => `<div class="mini-kpi"><div class="lbl">${l}</div><div class="big">${v}</div></div>`).join('');

  const tbl = (title, rows) => `<h3 style="font-family:var(--serif); font-weight:400; font-size:16px; margin:14px 0 6px;">${title}</h3>
    <table><thead><tr><th>Model / Variant</th><th class="num">Onset AUC</th><th class="num">Recov. AUC</th></tr></thead>
    <tbody>${rows.map(([n, k, src]) => `<tr><td>${n}</td><td class="num">${on[src][k].roc_auc.toFixed(4)}</td><td class="num">${rc[src][k].roc_auc.toFixed(4)}</td></tr>`).join('')}</tbody></table>`;

  document.getElementById('benchmark-tables').innerHTML =
    tbl('Model families (22-feature serving schema)', [
      ['Logistic Regression (OHE)', 'LogisticRegression', 'benchmark_val'],
      ['Random Forest (OHE)', 'RandomForest', 'benchmark_val'],
      ['HistGradientBoosting (cat.)', 'HistGradientBoosting', 'benchmark_val'],
      ['XGBoost (monotonic)', 'XGBoost_monotonic', 'benchmark_val'],
      ['LightGBM (monotonic)', 'LightGBM_monotonic', 'benchmark_val'],
      ['XGBoost (tuned)', 'XGBoost_tuned', 'benchmark_val'],
      ['LightGBM (tuned)', 'LightGBM_tuned', 'benchmark_val'],
    ].filter(([, k]) => on.benchmark_val[k])) +
    tbl('Signal ablation', [
      ['Symptom-only LR (4 items)', 'symptom_only_lr', 'ablations_val'],
      ['Structural only (no symptoms)', 'structural_no_symptoms_lgb', 'ablations_val'],
      ['Serving-21 universal (no country)', 'serving_21_universal_lgb', 'ablations_val'],
      ['Serving-22 UI model', 'serving_22_country_aware', 'ablations_val'],
      ['Full-76 research ceiling', 'full_76_features_lgb', 'ablations_val'],
    ]);

  document.getElementById('limits-content').innerHTML = `
    <p><strong>Onset calibration:</strong> ${on.calibration_method} (test Brier <code>${on.test_metrics_calibrated.brier}</code>, ECE <code>${on.test_metrics_calibrated.ece}</code>, vs. symptom-only LR ROC-AUC <code>${on.test_symptom_only_lr_baseline.roc_auc}</code>).</p>
    <p><strong>Recovery calibration:</strong> ${rc.calibration_method} (test Brier <code>${rc.test_metrics_calibrated.brier}</code>, ECE <code>${rc.test_metrics_calibrated.ece}</code>, vs. symptom-only LR ROC-AUC <code>${rc.test_symptom_only_lr_baseline.roc_auc}</code>).</p>
    <p><strong>23-country unseen transfer (LOCO):</strong> Onset mean AUC <code>${on.loco_summary.roc_auc_mean}</code> (range ${on.loco_summary.roc_auc_min}–${on.loco_summary.roc_auc_max}) · Recovery mean AUC <code>${rc.loco_summary.roc_auc_mean}</code> (range ${rc.loco_summary.roc_auc_min}–${rc.loco_summary.roc_auc_max}).</p>
    <p><strong>Key limitations:</strong> Self-report survey measurement; differential Year-2 attrition (younger respondents drop out more); cross-cultural baseline rate shifts (Poland onset 4.6% vs. Nigeria 39.3%); Israel omitted childhood abuse item (handled natively as missing, never imputed as zero); observational correlations are not causal treatment effects.</p>
  `;
}

function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
}

async function init() {
  buildSliders();
  const [atlasRes, metaRes] = await Promise.all([fetch('/atlas'), fetch('/model-card')]);
  const atlas = await atlasRes.json();
  const meta = await metaRes.json();
  ATLAS_DATA = atlas.countries || [];
  const sel = document.getElementById('country-select');
  sel.innerHTML = ATLAS_DATA.map(r => `<option value="${r.country_code}" ${r.country_code===22?'selected':''}>${r.country} (n=${r.n_panel.toLocaleString()})</option>`).join('');
  renderAtlasSVG();
  renderAtlas();
  renderEvidence(meta);
  applyStory('us_youth');
}
init();
</script>
</body>
</html>
"""
