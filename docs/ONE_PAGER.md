# ANAMNESIS — Executive One-Pager

**One-line thesis:** *Predicting 12-month transitions into psychological distress — and out of it — across 207,919 lives in 23 countries, while proving mathematically where global AI fails to transfer across cultures.*

---

## The Problem
Over one billion people globally live with anxiety or depression, and chronic loneliness carries mortality risk comparable to smoking up to 15 cigarettes a day. Yet organizations, insurers, universities, and health systems mostly measure distress **after** collapse — and increasingly deploy black-box wellness AI without calibration, abstention, or cross-cultural transfer audits.

## What ANAMNESIS Delivers
Built on the **Global Flourishing Study (Waves 1 & 2, Harvard × Baylor × Gallup × COS; $43.4M initiative, CC BY 4.0)**:
- **Dual-Trajectory Architecture:** Models silent **12-month Distress Onset** (`PHQ-4 < 6 → >= 6`, `N = 99,753`) separately from **12-month Recovery** (`PHQ-4 >= 6 → < 6`, `N = 26,243`).
- **Three Headline Empirical Findings:**
  1. **Life structure beats clinical symptoms alone:** A LightGBM model using *zero* PHQ/GAD/mental-health/suffering items and *zero* country identifiers achieves **0.7830 validation ROC-AUC** for Onset — outperforming the 4-item symptom-only logistic regression baseline (**0.7097**) by **+0.0733 AUC**. Our distilled 22-feature serving model reaches **0.8034 untouched test ROC-AUC** (**+0.0886** over symptom-only LR `0.7148`), **ECE = 0.0052**, and cuts asymmetric prevention cost by **35.2%**.
  2. **Mathematically honest uncertainty:** Split-conformal prediction (`α = 0.10`) hits **90.5% test coverage** on Onset (abstaining on only **8.1%**) and **91.6% coverage** on Recovery — automatically **abstaining on 66.7%** of distressed cases where unmeasured Year-2 life events dominate recovery.
  3. **The Global South transfer blind spot:** A 23-fold Leave-One-Country-Out audit shows strong transfer in high-income nations (UK **0.8334**, US **0.8235**, Sweden **0.8175**), but sharp degradation and under-prediction in **Nigeria (0.5337, -13.8 pp)**, **South Africa (0.5535, -9.2 pp)**, **India (0.5689, -7.5 pp)**, and **Tanzania (0.5797, -7.8 pp)**. Deploying uncalibrated Western mental-health AI globally is empirically unsafe.

## Production System (0 EUR Infrastructure)
- **Total serialized model footprint:** **0.56 MB** (`LightGBM` `0.383 MB` + `XGBoost` `0.178 MB`).
- **API & UI:** Stateless FastAPI microservice (`/health`, `/predict`, `/counterfactual`, `/predict/batch`, `/atlas`, `/model-card`) + editorial 3-tab web console (*The Mirror*, *Global Atlas*, *Evidence*) with exact native TreeSHAP explanations (additivity error `< 1e-6`).
- **Packaging:** Dockerized (`python:3.11-slim`, non-root, `HEALTHCHECK`), Render Blueprint (`render.yaml`, free tier), Cloud Run guide, automated `pytest` + `ruff` CI.

## Path to Real-World Value (Commercial & Grant Thesis)
1. **B2B Diagnostics & Retainers:** Deploy the audited longitudinal *Onset / Recovery* engine on clients' own anonymized workforce pulse or student-retention datasets to reduce preventable burnout and attrition.
2. **Vertical B2B / API Licensing:** EAP & corporate wellbeing platforms, preventive health insurers, and universities seeking calibrated early-warning signals with conformal abstention and auditable explanations.
3. **Non-Dilutive Research Grants:** Foundations backing open flourishing science (John Templeton, Wellcome Trust, Robert Wood Johnson, EU Horizon / WHO) and responsible cross-cultural AI validation.

*All results reflect observational longitudinal data (not clinical diagnoses) and are 100% reproducible via `python src/download_data.py && python -m src.prepare_data && python train.py`.*
