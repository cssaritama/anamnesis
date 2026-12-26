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
    X = pd.DataFrame([row], columns=features).astype("float32")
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
      --muted: #5b6770;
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
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }
    .wrap { max-width: 1180px; margin: 0 auto; padding: 28px 24px 64px; }
    header {
      border-bottom: 1px solid var(--line);
      padding-bottom: 20px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 16px;
    }
    .eyebrow {
      font-size: 11px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--muted);
      font-weight: 600;
      margin-bottom: 6px;
    }
    h1 {
      font-family: var(--serif);
      font-size: clamp(28px, 4vw, 40px);
      font-weight: 400;
      margin: 0;
      letter-spacing: -0.015em;
    }
    header > div:first-child { flex: 1 1 520px; }
    .subtitle { color: var(--muted); font-size: 14.5px; max-width: 650px; margin: 6px 0 0; }
    .nav { display: flex; gap: 6px; flex-wrap: nowrap; flex: none; }
    .tab-btn {
      border: 1px solid var(--line);
      background: var(--surface);
      color: var(--ink);
      padding: 8px 16px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .tab-btn.active { background: var(--ink); color: #fff; border-color: var(--ink); }
    .notice {
      margin: 18px 0 24px;
      padding: 12px 16px;
      background: var(--surface-alt);
      border-left: 3px solid var(--steel);
      font-size: 12.5px;
      color: var(--ink);
      border-radius: 0 6px 6px 0;
    }
    .notice strong { font-weight: 600; }
    .panel { display: none; }
    .panel.active { display: block; }
    .grid-2 { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 24px; align-items: start; }
    @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
    .card {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 22px;
    }
    .card h2 {
      font-family: var(--serif);
      font-size: 21px;
      font-weight: 400;
      margin: 0 0 4px;
    }
    .card .desc { font-size: 12.5px; color: var(--muted); margin: 0 0 18px; }
    .controls-top { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 18px; }
    select, .action-btn {
      font-family: var(--sans);
      font-size: 13px;
      padding: 9px 12px;
      border-radius: 6px;
      border: 1px solid var(--line);
      background: var(--bg);
      color: var(--ink);
    }
    .action-btn {
      background: var(--teal);
      color: #fff;
      border: none;
      font-weight: 600;
      cursor: pointer;
    }
    .action-btn:hover { opacity: 0.92; }
    .slider-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px 18px; }
    @media (max-width: 600px) { .slider-grid { grid-template-columns: 1fr; } }
    .field label {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--ink);
      font-weight: 500;
      margin-bottom: 4px;
    }
    .field label span.val { font-variant-numeric: tabular-nums; color: var(--steel); font-weight: 700; }
    input[type="range"] { width: 100%; accent-color: var(--steel); cursor: pointer; }
    .toggle-row { display: flex; gap: 16px; margin-top: 14px; flex-wrap: wrap; font-size: 12.5px; }
    .toggle-row label { display: flex; align-items: center; gap: 6px; cursor: pointer; color: var(--muted); }
    .kpi-hero { display: flex; align-items: baseline; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
    .prob-num {
      font-family: var(--serif);
      font-size: 56px;
      line-height: 1;
      font-variant-numeric: tabular-nums;
      letter-spacing: -0.02em;
    }
    .badge {
      display: inline-block;
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.06em;
    }
    .b-low { background: #e3f0ef; color: var(--teal); }
    .b-high { background: #f8e4e0; color: var(--risk); }
    .b-abstain { background: #f6ecd8; color: var(--ochre); }
    .bar-bg { height: 10px; background: var(--surface-alt); border-radius: 999px; overflow: hidden; margin: 14px 0 8px; }
    .bar-fill { height: 100%; border-radius: 999px; transition: width 0.25s ease; }
    .shap-list { margin-top: 14px; }
    .shap-row {
      display: grid;
      grid-template-columns: 165px 1fr 56px;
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
    .cf-delta { font-family: var(--serif); font-size: 26px; font-variant-numeric: tabular-nums; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { padding: 9px 8px; border-bottom: 1px solid var(--line); text-align: left; }
    th { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); cursor: pointer; }
    td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
    .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }
    .mini-kpi { background: var(--bg); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; display: flex; flex-direction: column; justify-content: space-between; }
    .mini-kpi .lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); }
    .mini-kpi .big { font-family: var(--serif); font-size: 28px; margin-top: 4px; font-variant-numeric: tabular-nums; }
    footer {
      margin-top: 40px;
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
    <div>
      <div class="eyebrow">Systems Intelligence · Global Flourishing Study (23 Countries)</div>
      <h1>ANAMNESIS</h1>
      <p class="subtitle">
        A longitudinal observatory estimating 12-month onset of psychological distress and recovery trajectories
        from <strong>207,919 lives</strong> — with calibrated probabilities, conformal abstention, and exact TreeSHAP explanations.
      </p>
    </div>
    <nav class="nav" role="tablist">
      <button class="tab-btn active" onclick="showTab('mirror', this)">The Mirror</button>
      <button class="tab-btn" onclick="showTab('atlas', this)">Global Atlas</button>
      <button class="tab-btn" onclick="showTab('evidence', this)">Evidence &amp; Model Card</button>
    </nav>
  </header>

  <div class="notice">
    <strong>Ethical &amp; privacy boundary:</strong> Stateless research interface — <strong>zero inputs are saved</strong>.
    Outputs reflect population-level statistical patterns from observational survey data, <strong>not a clinical diagnosis</strong>.
    If you or someone you know is in distress, visit <a href="https://findahelpline.com/" target="_blank" rel="noopener">findahelpline.com</a> for free, confidential local support.
  </div>

  <!-- TAB 1: THE MIRROR -->
  <section id="tab-mirror" class="panel active">
    <div class="grid-2">
      <div class="card">
        <h2>Baseline profile (Year 1)</h2>
        <p class="desc">Load any real country median from the Global Flourishing Study, then explore how each factor shifts the 12-month trajectory.</p>
        <div class="controls-top">
          <select id="country-select" onchange="loadCountryPreset(this.value)"></select>
          <select id="task-select" onchange="runScore()">
            <option value="auto">Auto cohort (PHQ-4 &ge; 6 &rarr; Recovery)</option>
            <option value="onset">Force: Distress Onset (Y1 &lt; 6)</option>
            <option value="recovery">Force: Recovery (Y1 &ge; 6)</option>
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
        <p class="desc" id="res-interp" style="margin-bottom:8px;">Adjust baseline sliders to evaluate a calibrated trajectory.</p>
        <div style="font-size:11.5px; color:var(--muted);" id="res-meta"></div>

        <h3 style="font-family:var(--serif); font-size:16px; font-weight:400; margin:20px 0 6px;">Exact TreeSHAP drivers (log-odds)</h3>
        <div class="shap-list" id="shap-list"></div>

        <div class="cf-box">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap;">
            <div>
              <div class="eyebrow" style="margin:0;">Counterfactual Stress-Test</div>
              <div style="font-size:12px; color:var(--muted);">+2 belonging · +2 purpose · +2 exercise days · -2 loneliness</div>
            </div>
            <button class="action-btn" onclick="runCounterfactual()">Simulate levers</button>
          </div>
          <div id="cf-result" style="margin-top:10px; font-size:12.5px; color:var(--muted);">
            Click “Simulate levers” to compare the model’s observational perturbation.
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: GLOBAL ATLAS -->
  <section id="tab-atlas" class="panel">
    <div class="card">
      <h2>23-Country Trajectory Atlas &amp; Transfer Audit</h2>
      <p class="desc">Weighted Year 1 → Year 2 population estimates paired with unseen-country Leave-One-Country-Out (LOCO) ROC-AUC. Click column headers to sort.</p>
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
              <th class="num" onclick="sortAtlas('loco_onset_auc')">LOCO Onset AUC</th>
              <th class="num" onclick="sortAtlas('loco_recovery_auc')">LOCO Recov. AUC</th>
            </tr>
          </thead>
          <tbody id="atlas-body"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 3: EVIDENCE & MODEL CARD -->
  <section id="tab-evidence" class="panel">
    <div class="metrics-grid" id="evidence-kpis"></div>
    <div class="grid-2">
      <div class="card">
        <h2>Validation Benchmark &amp; Ablation</h2>
        <p class="desc">Strict anti-leakage baseline (_Y1 only). Compare symptom-only baseline vs. structural-only (no PHQ/GAD) vs. serving 22-feature model vs. 76-feature research ceiling.</p>
        <div id="benchmark-tables"></div>
      </div>
      <div class="card">
        <h2>Calibration, Conformal &amp; Limitations</h2>
        <p class="desc">Every calibrator, split-conformal quantile (&alpha;=0.10), and threshold is fit strictly on validation data and audited once on untouched held-out test records.</p>
        <div id="limits-content" style="font-size:13px; color:var(--ink); line-height:1.6;"></div>
      </div>
    </div>
  </section>

  <footer>
    <span>Data: Harvard Human Flourishing Program · Baylor · Gallup · COS — <a href="https://doi.org/10.17605/OSF.IO/3JTZ8" target="_blank" rel="noopener">DOI 10.17605/OSF.IO/3JTZ8</a> (CC BY 4.0)</span>
    <span>ANAMNESIS v1.0 · Stateless API: <a href="/docs">/docs</a> · <a href="/model-card">/model-card</a></span>
  </footer>
</div>

<script>
const SLIDER_DEFS = [
  { key: 'age', label: 'Age (years)', min: 18, max: 90, step: 1, val: 30 },
  { key: 'phq4_y1', label: 'Baseline distress (PHQ-4)', min: 0, max: 12, step: 1, val: 3 },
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

let ATLAS_DATA = [];
let SORT_KEY = 'youth_vs_older_gap';
let SORT_ASC = true;
let DEBOUNCE = null;

function buildSliders() {
  const host = document.getElementById('sliders');
  host.innerHTML = SLIDER_DEFS.map(s => `
    <div class="field">
      <label>${s.label} <span class="val" id="v_${s.key}">${s.val}</span></label>
      <input type="range" id="${s.key}" min="${s.min}" max="${s.max}" step="${s.step}" value="${s.val}"
        oninput="document.getElementById('v_${s.key}').textContent=this.value; scheduleScore();" />
    </div>
  `).join('');
}

function getPayload() {
  const p = {
    country_code: parseInt(document.getElementById('country-select').value || '22', 10),
    task: document.getElementById('task-select').value,
    abused_child_y1: document.getElementById('abused_child_y1').checked ? 1 : 0,
    outsider_child_y1: document.getElementById('outsider_child_y1').checked ? 1 : 0,
    close_to_y1: document.getElementById('close_to_y1').checked ? 1 : 0,
  };
  for (const s of SLIDER_DEFS) {
    p[s.key] = parseFloat(document.getElementById(s.key).value);
  }
  return p;
}

function loadCountryPreset(code) {
  const c = ATLAS_DATA.find(r => String(r.country_code) === String(code));
  if (!c) return;
  const d = c.preset_defaults || {};
  for (const s of SLIDER_DEFS) {
    if (d[s.key] !== undefined) {
      let val = d[s.key];
      val = Math.max(s.min, Math.min(s.max, Math.round(val / s.step) * s.step));
      document.getElementById(s.key).value = val;
      document.getElementById('v_' + s.key).textContent = val;
    }
  }
  document.getElementById('abused_child_y1').checked = (d.abused_child_y1 || 0) >= 0.5;
  document.getElementById('outsider_child_y1').checked = (d.outsider_child_y1 || 0) >= 0.5;
  document.getElementById('close_to_y1').checked = (d.close_to_y1 ?? 1) >= 0.5;
  runScore();
}

function scheduleScore() {
  clearTimeout(DEBOUNCE);
  DEBOUNCE = setTimeout(runScore, 120);
}

async function runScore() {
  const res = await fetch('/predict', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(getPayload())
  });
  const data = await res.json();
  const pct = (data.probability_calibrated * 100).toFixed(1) + '%';
  const isOnset = data.task === 'onset';
  document.getElementById('res-task-label').textContent =
    isOnset ? 'COHORT A · 12-MONTH DISTRESS ONSET PROBABILITY' : 'COHORT B · 12-MONTH RECOVERY PROBABILITY';
  const pEl = document.getElementById('res-prob');
  pEl.textContent = pct;
  pEl.style.color = isOnset ? 'var(--risk)' : 'var(--teal)';

  const bar = document.getElementById('res-bar');
  bar.style.width = (data.probability_calibrated * 100).toFixed(1) + '%';
  bar.style.background = isOnset ? 'var(--risk)' : 'var(--teal)';

  const t = data.conformal.certainty_tier;
  const badge = document.getElementById('res-tier');
  if (data.priority_review_flag) {
    badge.className = 'badge b-high';
    badge.textContent = isOnset ? 'ELEVATED vs τ* · REVIEW' : 'LOW RECOVERY vs τ* · SUPPORT';
  } else if (t === 'ABSTAIN_UNCERTAIN') {
    badge.className = 'badge b-abstain';
    badge.textContent = 'CONFORMAL ABSTAIN · REVIEW';
  } else if (t === 'CONFIDENT_HIGH') {
    badge.className = 'badge ' + (isOnset ? 'b-high' : 'b-low');
    badge.textContent = isOnset ? 'HIGH RISK · SET {1}' : 'LIKELY RECOVERY · SET {1}';
  } else {
    badge.className = 'badge b-low';
    badge.textContent = isOnset ? 'BELOW τ* · SET {0}' : 'CONFORMAL SET {0}';
  }

  document.getElementById('res-interp').textContent = data.interpretation;
  document.getElementById('res-meta').textContent =
    `Model: ${data.model_architecture} · Calibration: ${data.calibration_method} · ` +
    `τ* = ${data.decision_threshold} · Conformal set (90% target): {${data.conformal.prediction_set.join(', ')}}`;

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
      <div class="num" style="color:${color}; font-weight:600;">${v >= 0 ? '+' : ''}${v.toFixed(3)}</div>
    </div>`;
  }).join('');
}

async function runCounterfactual() {
  const res = await fetch('/counterfactual', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      baseline: getPayload(),
      lever_deltas: { belonging_y1: 2, life_purpose_y1: 2, days_exercise_y1: 2, lonely_rev_y1: -2 }
    })
  });
  const d = await res.json();
  const sign = d.probability_delta_pp > 0 ? '+' : '';
  const good = (d.task === 'onset' && d.probability_delta_pp < 0) || (d.task === 'recovery' && d.probability_delta_pp > 0);
  document.getElementById('cf-result').innerHTML = `
    <div style="display:flex; align-items:baseline; gap:14px; flex-wrap:wrap;">
      <span class="cf-delta" style="color:${good ? 'var(--teal)' : 'var(--ochre)'};">${sign}${d.probability_delta_pp.toFixed(1)} pp</span>
      <span>${(d.baseline_probability*100).toFixed(1)}% &rarr; <strong>${(d.counterfactual_probability*100).toFixed(1)}%</strong> (${d.task})</span>
    </div>
    <div style="font-size:11.5px; margin-top:4px;">${d.caveat}</div>
  `;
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
    return `<tr>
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

function renderEvidence(meta) {
  if (!meta || !meta.tasks) return;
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
      ['Logistic Regression', 'LogisticRegression', 'benchmark_val'],
      ['Random Forest', 'RandomForest', 'benchmark_val'],
      ['HistGradientBoosting', 'HistGradientBoosting', 'benchmark_val'],
      ['XGBoost (tuned)', 'XGBoost_tuned', 'benchmark_val'],
      ['LightGBM (tuned)', 'LightGBM_tuned', 'benchmark_val'],
    ]) +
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
  btn.classList.add('active');
}

async function init() {
  buildSliders();
  const [atlasRes, metaRes] = await Promise.all([fetch('/atlas'), fetch('/model-card')]);
  const atlas = await atlasRes.json();
  const meta = await metaRes.json();
  ATLAS_DATA = atlas.countries || [];
  const sel = document.getElementById('country-select');
  sel.innerHTML = ATLAS_DATA.map(r => `<option value="${r.country_code}" ${r.country_code===22?'selected':''}>${r.country} (n=${r.n_panel.toLocaleString()})</option>`).join('');
  renderAtlas();
  renderEvidence(meta);
  loadCountryPreset(22);
}
init();
</script>
</body>
</html>
"""
