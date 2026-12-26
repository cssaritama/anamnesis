# ANAMNESIS — Project Specification

**Course:** Machine Learning Zoomcamp 2026 — Capstone 1 (DataTalks.Club)  
**Submission deadline:** Monday, January 4, 2027, 23:00 GMT+00:00  
**Peer review window:** January 5–11, 2027 (3 required evaluations)  
**Repository profile:** `coursework` (public, €0 infrastructure budget)  
**Author:** Carlos Saritama

---

## 1. Result Statement

Build, rigorously validate, containerize, and deploy **ANAMNESIS**, a longitudinal human-trajectory intelligence engine trained on the **Global Flourishing Study (Waves 1 & 2, N = 207,919 baseline; N = 128,868 longitudinal pairs across 23 countries and territories)**, that predicts 12-month **Onset** of moderate-to-severe psychological distress (`PHQ-4 >= 6`) among non-distressed adults and 12-month **Recovery** among distressed adults — returning calibrated probabilities, conformal uncertainty abstention tiers, exact TreeSHAP explanations, and counterfactual lever diagnostics through an audited FastAPI service and minimalist editorial web interface at **€0 operating cost**.

---

## 2. Scientific & Ethical Boundaries

1. **Not a clinical diagnostic tool:** Outputs represent population-level statistical transition probabilities derived from observational longitudinal survey data, not medical diagnoses, individual clinical prognoses, or therapy recommendations.
2. **Privacy by design:** The deployed web console performs stateless inference only. It stores zero user inputs, identifiers, cookies, or telemetry payloads.
3. **Licensed provenance (CC BY 4.0):**
   - Source: Harvard University Human Flourishing Program, Baylor University, Gallup, and Center for Open Science (COS).
   - Parent OSF DOI: `https://doi.org/10.17605/OSF.IO/3JTZ8`
   - Waves 1 & 2 Documentation DOI: `https://doi.org/10.17605/OSF.IO/C8HBK`
   - Non-sensitive file: `gfs_all_countries_wave2.csv` (`123,447,801` bytes, SHA-256 `3d2533f99e55fe3f73e3bfed6648304196a003494ed4f5fed36cee2ef0abee47`, downloaded from `https://osf.io/download/vrejf/`).
   - License: CC BY 4.0 (`https://creativecommons.org/licenses/by/4.0/legalcode`).
4. **Honesty about observational limits:** Survey data reflects self-reports, differential wave-2 retention (e.g., mean baseline age `49.01` completed vs. `40.54` dropped; China `90.5%` vs. Hong Kong `23.5%`), and cross-cultural response styles. Associations highlighted by SHAP or counterfactual perturbations are predictive, **not proven causal interventions**.

---

## 3. Target Definitions (Codebook-Verified)

Both clinical screening items are reverse-coded strictly per `GFS_codebook_wave2.pdf` (`1 = Nearly every day -> 3`, `2 = More than half the days -> 2`, `3 = Several days -> 1`, `4 = Not at all -> 0`):

- **`PHQ-2`** (`0..6`): `(4 - DEPRESSED) + (4 - INTEREST)`
- **`GAD-2`** (`0..6`): `(4 - FEEL_ANXIOUS) + (4 - CONTROL_WORRY)`
- **`PHQ-4`** (`0..12`): `PHQ-2 + GAD-2`
- **Distress state:** `distressed = 1` if `PHQ-4 >= 6` (moderate-to-severe psychological distress screening threshold), else `0`.

Two longitudinal transition cohorts (complete `PHQ-4` in both `Y1` and `Y2`, `N = 125,996`):

| Cohort | Eligibility (`Y1`) | Target (`Y2`) | Approx. N | Approx. Event Rate | Decision Meaning |
| --- | --- | --- | :---: | :---: | --- |
| **`onset`** | `PHQ-4_Y1 < 6` | `1` if `PHQ-4_Y2 >= 6` | `99,753` | `12.8%` | Silent 12-month deterioration early warning |
| **`recovery`** | `PHQ-4_Y1 >= 6` | `1` if `PHQ-4_Y2 < 6` | `26,243` | `46.2%` | Protective/modifiable factors separating recovery from persistence |

*(Secondary exploratory analysis in EDA: frequent loneliness `LONELY_REV >= 7`, severe suffering `SUFFERING == 1`, and Harvard's youth-vs-older flourishing gap across 23 countries.)*

---

## 4. Anti-Leakage & Validation Protocol

1. **Feature wall:** Strictly baseline `_Y1` and invariant recruitment variables. Zero `_Y2`, `WAVE_Y2`, `DOI_ANNUAL_Y2`, `FULL_PARTIAL_Y2`, or Year-2 weights enter feature matrices `X`. Enforced by automated unit test (`tests/test_features.py`).
2. **Missing/sentinel decoding:** Blank strings `' '`, `-98`, `-998` (saw/skipped), `98`, `998` (don't know), `99`, `999` (refused), and `97` on applicable items are explicitly converted to `NaN` (not treated as extreme numeric values).
3. **Splitting strategy:**
   - Stratified `60% / 20% / 20%` (`train / val / test`, `seed = 42`), stratified jointly on `(COUNTRY, target)` to preserve country balance across splits.
   - **Calibration + Conformal split:** Fit probability calibrator (isotonic vs. Platt) and split-conformal nonconformity thresholds strictly on validation predictions (never test).
   - **Leave-One-Country-Out (LOCO) audit:** 23-fold cross-national generalization test (train on 22 countries, evaluate on the unseen 23rd country) to measure universal vs. culturally specific predictability.
   - **Baseline & Ablation:**
     - Compare against a naive prevalence baseline AND a **symptom-only baseline** (`PHQ-2_Y1`, `GAD-2_Y1`, `MENTAL_HEALTH_Y1`).
     - Compare **Full Research Model** (all domain features + country) vs. **Universal Structural Model** (no `COUNTRY`, no `PHQ-4_Y1` symptoms) vs. **Distilled Serving Model** (18 human-interpretable inputs powering the live UI).
4. **Falsification criteria:**
   - Approach is refuted as non-informative if the best tuned model fails to beat the **symptom-only Logistic Regression baseline** on held-out ROC-AUC and PR-AUC, or if empirical split-conformal coverage deviates materially from the target `90%` (`1 - alpha`, `alpha = 0.10`) on test data.
   - Any weak LOCO country results (e.g., high cultural shift) must be reported explicitly rather than smoothed over.

---

## 5. Evaluation Rubric Mapping (Target: 16/16 + 9 Peer Reviews)

| Criterion | Max | Implementation Evidence |
| --- | :---: | --- |
| Problem description | 2 | Executive `README.md` with human/economic context, diagrams, and ethical scope |
| Extensive EDA | 2 | `notebook.ipynb` + 300 DPI figures (attrition, distributions, age paradox, childhood imprint, transitions, correlations, MI) |
| Model training & tuning | 3 | 7 models (LogisticRegression & RandomForest OHE, HistGradientBoosting cat., XGBoost & LightGBM tuned & monotonic), CV, LOCO, calibration, conformal abstention |
| Export notebook to script | 1 | Standalone `train.py` CLI producing serialized models + `model/metadata.json` |
| Reproducibility | 1 | `src/download_data.py` (SHA-256 verified) + `data/processed/anamnesis_panel.parquet` (CC BY 4.0) + deterministic seed `42` |
| Model deployment | 1 | `predict.py` FastAPI service (`/health`, `/predict`, `/counterfactual`, `/predict/batch`, `/atlas`, `/model-card`) + 4-tab editorial web console + ROI calculator |
| Dependency & env management | 2 | `requirements.txt` + `pyproject.toml` + `venv` & editable install instructions |
| Containerization | 2 | `Dockerfile` (`python:3.11-slim`, `xgboost-cpu==3.2.0`, non-root, `HEALTHCHECK`), CI `docker-smoke` verified (`759 MB`, `129.1 MiB` RAM) |
| Cloud deployment | 2 | `render.yaml` + live Render URL (`https://anamnesis-observatory.onrender.com/`, €0) + `deploy/cloudrun.md` |
