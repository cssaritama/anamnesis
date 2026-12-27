# ANAMNESIS

### A Longitudinal Observatory of Human Distress Onset, Recovery & Cross-Cultural AI Transfer

[![CI](https://github.com/cssaritama/anamnesis/actions/workflows/ci.yml/badge.svg)](https://github.com/cssaritama/anamnesis/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render%20€0-1F6E6C.svg)](https://anamnesis-observatory.onrender.com/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-314E6E.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168-1F6E6C.svg)](https://fastapi.tiangolo.com/)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-GFS%20CC%20BY%204.0-C68B2C.svg)](https://doi.org/10.17605/OSF.IO/3JTZ8)
[![Docker](https://img.shields.io/badge/Docker-Containerized-14212B.svg)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-5B6770.svg)](LICENSE)

> **What if the signals that predict human psychological distress a year before it strikes are not primarily today’s clinical symptoms — and what if a model trained on rich nations quietly fails in the Global South?**

**ANAMNESIS** is an end-to-end, reproducible, stateless machine learning system built on the **Global Flourishing Study (Waves 1 & 2, N = 207,919 adults across 23 countries and territories)** — a landmark longitudinal initiative led by **Harvard University’s Human Flourishing Program, Baylor University, Gallup, and the Center for Open Science (COS)**.

> **Live Deployment (€0 Free Tier):** [https://anamnesis-observatory.onrender.com/](https://anamnesis-observatory.onrender.com/) *(first request after idle sleep may take ~30–50 s while Render wakes the container)*  
> **Ethical boundary:** Outputs are **population-level observational transition probabilities**, **not** medical diagnoses, clinical prognoses, or causal treatment claims. The deployed interface stores **zero** user data. For confidential support worldwide, visit [findahelpline.com](https://findahelpline.com/).

---

## Live Findings at a Glance

| Discovery | Verified Result (Untouched Held-Out Test / LOCO) |
| --- | --- |
| **Non-symptom life structure beats clinical symptoms alone** | Onset validation ROC-AUC: **`0.7830`** *(zero PHQ/GAD/mental-health/suffering items, zero country)* vs. **`0.7097`** *(4-item symptom-only LR)* — **`+0.0733` AUC lift** |
| **Monotonic 22-feature model beats the 76-feature ceiling** | Onset test ROC-AUC **`0.8035`** (`+0.0887` over symptom-only LR `0.7148`), **ECE = `0.0054`**, **Brier = `0.0959`**, prevention cost **`-36.4%`** (`638.8 → 406.2` / 1k); domain monotonicity guarantees sensible “What if…” counterfactuals |
| **Conformal abstention enforces epistemic humility** | Split-conformal (`α = 0.10`): **`90.26%`** test coverage on Onset (**`7.6%`** abstained) vs. **`90.74%`** on Recovery (**`64.3%`** abstained — human recovery is far noisier) |
| **Global South AI-transfer blind spot exposed** | 23-fold Leave-One-Country-Out Onset AUC: **UK `0.8334`**, **US `0.8235`**, **Sweden `0.8175`** vs. **Nigeria `0.5337` (`-13.8 pp` under-predicted)**, **South Africa `0.5535` (`-9.2 pp`)**, **India `0.5689` (`-7.5 pp`)** |
| **Ultra-lean production footprint** | Total serialized artifacts: **`0.332 MB`** (`LightGBM_monotonic` Onset `0.209 MB` + Recovery `0.123 MB`), exact native TreeSHAP (`<1 ms`, zero `shap` bloat in Docker) |

---

## 1. Problem Description & Motivation

More than one billion people worldwide live with anxiety or depression, and chronic loneliness carries mortality risks comparable to major physical health hazards. Organizations, universities, health insurers, and public agencies largely react **after** distress becomes acute.

**ANAMNESIS** frames the problem as two disjoint 12-month longitudinal transitions using the clinically validated **PHQ-4** composite (`PHQ-2` depression + `GAD-2` anxiety, `0..12`, threshold `>= 6` moderate-to-severe distress):

1. **Cohort A — Silent Distress Onset (`Y1 < 6 → Y2 ≥ 6`, `N = 99,753`, `12.81%` onset rate):**  
   Among adults who do **not** meet distress criteria today, who quietly deteriorates within 12 months? *(Eliminates trivial persistence cheating.)*
2. **Cohort B — Recovery & Resilience (`Y1 ≥ 6 → Y2 < 6`, `N = 26,243`, `46.18%` recovery rate):**  
   Among adults already distressed, which baseline structural, relational, and existential signals distinguish recovery from chronic persistence?

Every prediction is wrapped in a three-layer trust envelope: **isotonic probability calibration**, **split-conformal abstention** (refusing to overclaim when uncertain), and **exact TreeSHAP driver attribution** — enabling responsible human-in-the-loop review rather than automated labeling.

---

## 2. System Architecture

![ANAMNESIS End-to-End Longitudinal Decision Architecture](docs/figures/system_architecture.png)

*(Scalable vector version: [docs/figures/system_architecture.svg](docs/figures/system_architecture.svg))*

---

## 3. Dataset Provenance & Codebook Fidelity

- **Dataset:** Global Flourishing Study (GFS), Waves 1 & 2 Non-Sensitive Release (`gfs_all_countries_wave2.csv`).
- **Creators:** Harvard University Human Flourishing Program, Baylor University, Gallup, and Center for Open Science (COS).
- **DOIs:** [10.17605/OSF.IO/3JTZ8](https://doi.org/10.17605/OSF.IO/3JTZ8) · [10.17605/OSF.IO/C8HBK](https://doi.org/10.17605/OSF.IO/C8HBK)
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode) (permits sharing & adaptation with attribution).
- **Integrity:** Raw CSV (`123,447,801` bytes) SHA-256 verified against OSF: `3d2533f99e55fe3f73e3bfed6648304196a003494ed4f5fed36cee2ef0abee47`.
- **Reproducibility:** The cleaned, codebook-verified panel (`207,919 × 99`, **`7.94 MB`** ZSTD Parquet) is committed in `data/processed/anamnesis_panel.parquet` so reviewers can execute `notebook.ipynb` and `train.py` immediately, while `python src/download_data.py --include-codebook` reproduces everything from the raw OSF source.

### Critical Data Quality Checks (Codebook-Verified)
- Blank strings `' '`, `-98/-998` (skipped), `98/998` (DK), and `99/999` (Refused) are explicitly decoded to `NaN` — never treated as extreme numeric values.
- `DEPRESSED`, `INTEREST`, `FEEL_ANXIOUS`, and `CONTROL_WORRY` are reverse-coded (`4 - x` → `0..3`) per `docs/GFS_codebook_wave2.pdf` to form `PHQ-2`, `GAD-2`, and `PHQ-4`.
- `LONELY` (`0 = Always` → `10 = Never`) is reversed (`10 - x`) so higher values represent greater loneliness burden.
- **Israel** legitimately omitted `ABUSED_Y1` — preserved as `NaN` (`null` in Atlas), never imputed as zero.
- **Attrition bias disclosed:** Wave-2 completers average **`49.01` years** old vs. **`40.54` years** for dropouts; country retention spans `90.5%` (China) to `23.5%` (Hong Kong).

---

## 4. Exploratory Data Analysis Highlights

### 4.1 The Fractured U-Curve Across 23 Countries
In **14 of 23 countries**, young adults (ages 18–29) report **lower** life satisfaction than older adults (ages 60+) — led by **Hong Kong (`-1.51`)**, **United States (`-1.40`)**, **Australia (`-1.33`)**, and **Sweden (`-1.33`)**.

![The Fractured U-Curve Across 23 Countries](docs/figures/fig1_youth_paradox_atlas.png)

### 4.2 Echoes of Childhood, Loneliness & 12-Month Transitions
Retrospective childhood adversity (`ABUSED_Y1`, `OUTSIDER_Y1`), loneliness burden, and baseline distress show strong, monotonic relationships with 12-month transition probabilities across `N = 125,996` longitudinal pairs.

![Childhood Echoes, Loneliness, and Y1 to Y2 Transitions](docs/figures/fig2_childhood_and_transitions.png)

---

## 5. Modeling, Ablation, Calibration & Cross-Cultural Transfer

All splits (`60/20/20`, `seed = 42`) are stratified jointly on `(country_code, target)`. An automated `pytest` guard (`assert_no_leakage`) blocks every `_Y2`, weight, and target field from entering feature matrices.

### 5.1 Multi-Family Validation Benchmark (22-Feature Serving Schema)

Categorical `country_code` is handled natively (no arbitrary integer ordering): `OneHotEncoder` for `LogisticRegression` and `RandomForest`, `categorical_features` for `HistGradientBoosting`, and `pd.CategoricalDtype` for `LightGBM` and `XGBoost`. Domain-justified **monotonicity constraints** on psychological risk/protective factors (leaving `age` and `country_code` unconstrained) are selected whenever validation ROC-AUC stays within `0.006` of the unconstrained best — preventing erratic “What if…” counterfactual reversals.

| Model Family | Onset ROC-AUC | Onset PR-AUC | Onset LogLoss | Recovery ROC-AUC | Recovery PR-AUC | Recovery LogLoss |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression` (OHE) | `0.7982` | `0.3343` | `0.3186` | `0.6786` | `0.6236` | `0.6390` |
| `RandomForest` (OHE) | `0.8002` | `0.3425` | `0.3170` | `0.6788` | `0.6206` | `0.6410` |
| `HistGradientBoosting` (cat.) | `0.8034` | `0.3419` | `0.3133` | `0.6794` | `0.6260` | `0.6382` |
| `XGBoost_monotonic` | `0.8034` | `0.3461` | `0.3136` | `0.6836` | `0.6294` | `0.6358` |
| **`LightGBM_monotonic` (selected)** | **`0.8039`** | **`0.3462`** | **`0.3131`** | **`0.6841`** | **`0.6300`** | **`0.6357`** |
| `XGBoost_tuned` | `0.8051` | `0.3459` | `0.3123` | `0.6848` | `0.6326` | `0.6346` |
| `LightGBM_tuned` | `0.8054` | `0.3487` | `0.3121` | `0.6858` | `0.6316` | `0.6346` |

### 5.2 Signal Ablation & Non-Triviality Audit (Validation ROC-AUC)

| Feature Set | Onset AUC | Recovery AUC | Scientific Meaning |
| --- | :---: | :---: | --- |
| `symptom_only_lr` (4 PHQ/GAD/MH items) | `0.7097` | `0.6383` | Clinical baseline alone |
| **`structural_no_symptoms_lgb`** *(no PHQ/GAD/MH/suffering, no country)* | **`0.7830`** | **`0.6665`** | Life structure, childhood & meaning carry huge independent signal |
| `serving_21_universal_lgb` (no country code) | `0.7895` | `0.6702` | Universal country-free feature set |
| `full_76_features_lgb` (all `_Y1` domains + Big Five + childhood) | `0.8001` | `0.6738` | Full research ceiling |
| **`serving_22_country_aware` (`LightGBM_monotonic`, deployed)** | **`0.8039`** | **`0.6841`** | Every slider in *The Mirror* is a real monotonic model input |

![Model Selection Benchmark and Non-Triviality Ablation](docs/figures/fig3_ablation_and_benchmark.png)

### 5.3 Calibration, Split-Conformal Coverage & Asymmetric Prevention Cost (Untouched Test Set)

| Metric | Onset (`N = 19,951`, `C_FN=5`) | Recovery (`N = 5,249`, `C_FN=2`) |
| --- | :---: | :---: |
| **5-Fold Stratified CV ROC-AUC** | `0.8034 ± 0.0056` | `0.6766 ± 0.0038` |
| **Test ROC-AUC / PR-AUC (raw → calibrated)** | `0.8042→0.8035` / `0.3438→0.3344` | `0.6799→0.6789` / `0.6280→0.6154` |
| **Test Brier / ECE (calibrated)** | `0.0959` / **`0.0054`** | `0.2235` / `0.0203` |
| **Conformal coverage (target `90%`)** | **`90.26%`** (`7.6%` abstained) | **`90.74%`** (**`64.3%`** abstained) |
| **Optimal `τ*` (Recall / Precision)** | `0.1350` (`76.4%` / `27.7%`) | `0.2900` (`87.8%` / `53.0%`) |
| **Expected cost / 1k (`τ=0.50 → τ*`)** | **`638.8 → 406.2` (`-36.4%`)** | **`595.7 → 472.7` (`-20.7%`)** |

*Honesty note:* Screening at high recall (`76.4%`) for a `12.8%` base-rate Onset event implies a **`72.3%` false-alarm share** among flagged cases (`5,090 / 7,043` at `τ* = 0.1350`), making outputs suitable strictly for low-cost, supportive outreach — never punitive or clinical decisions. Likewise, isotonic calibration slightly trims raw PR-AUC/log-loss on the untouched test set (`Onset` raw Brier `0.0959` / ECE `0.0057` vs. cal. `0.0959` / `0.0054`; `Recovery` raw `0.2230` / `0.0213` vs. cal. `0.2235` / `0.0203`).

![Calibration Reliability, Split-Conformal Coverage, and Cost Curve](docs/figures/fig4_calibration_conformal_cost.png)

### 5.4 Exact Native TreeSHAP & 23-Country Leave-One-Country-Out (LOCO) Transfer

![Exact TreeSHAP Drivers and 23-Country LOCO Audit](docs/figures/fig5_shap_and_loco_23countries.png)

Across 23 unseen-country folds (country-free model), Onset ROC-AUC averages **`0.6944`** (`0.8334` UK, `0.8235` US, `0.8175` Sweden) but drops sharply in **Nigeria (`0.5337`, `-13.8 pp` under-prediction)**, **South Africa (`0.5535`, `-9.2 pp`)**, **India (`0.5689`, `-7.5 pp`)**, and **Tanzania (`0.5797`, `-7.8 pp`)**. Recovery LOCO averages **`0.6525`** (`0.5603–0.7365`), with **China** exhibiting a **`-30.9 pp`** baseline recovery shift (`71.2%` observed vs. `40.3%` predicted). See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for full disclosure.

---

## 6. Reproducibility & Local Setup

### Option A: Standard Python Virtual Environment (`venv`)
```bash
git clone https://github.com/cssaritama/anamnesis.git
cd anamnesis

python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: Editable `pyproject.toml` Install (incl. Dev/Notebook Tools)
```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
```

### Full End-to-End Reproduction Pipeline
```bash
# 1. Optional: re-download raw 123 MB GFS Wave 2 CSV & official codebook PDF (SHA-256 verified)
python src/download_data.py --include-codebook

# 2. Rebuild clean 7.94 MB Parquet panel & aggregate country profiles
python -m src.prepare_data

# 3. Train Onset & Recovery models, run CV + 23-fold LOCO, export artifacts & metadata.json
python train.py

# 4. Re-render 300 DPI publication figures
python -m src.generate_figures

# 5. Rebuild & headlessly execute notebook.ipynb
python -m src.build_notebook

# 6. Run automated test & lint suite
python -m pytest -v
ruff check src tests train.py predict.py test_service.py
```

*(Equivalent shortcuts are available via `Makefile`: `make download`, `make data`, `make train`, `make figures`, `make notebook`, `make test`, `make serve`.)*

---

## 7. Web Service, Editorial Console & API

Start the FastAPI microservice locally:
```bash
uvicorn predict:app --host 0.0.0.0 --port 9696
```

Open **`http://localhost:9696/`** for the stateless 4-tab editorial web console:
- **Overview:** plain-language mission, three headline discoveries, honest comparison against existing tools, and real-world use cases.
- **The Mirror:** load story presets or any of the 23 real country medians, adjust Year-1 factors, read the calibrated 12-month trajectory in plain English, inspect TreeSHAP drivers, and run “What if…” stress-tests.
- **Global Atlas:** clickable inline SVG dumbbell chart of the youth-vs-older satisfaction gap + sortable 23-country table with unseen-country LOCO metrics.
- **Evidence & Model Card:** live audited metrics from `model/metadata.json`, 7-model benchmark table, ablations, **Cohort Screening Impact Calculator** (`1,000–100,000` adults derived from real test confusion counts), limitations, and crisis resources.

![ANAMNESIS Editorial Web Console — Story Overview](docs/figures/ui_evidence_console.png)

![ANAMNESIS Evidence & Cohort Screening Impact Calculator](docs/figures/ui_impact_calculator.png)

### Example API Calls

```bash
# Health check
curl -fsS http://localhost:9696/health

# Single trajectory prediction (auto-selects Onset for PHQ-4 < 6, Recovery for PHQ-4 >= 6)
curl -fsS -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 22,
    "country_code": 22,
    "phq4_y1": 3,
    "mental_health_y1": 6,
    "suffering_sev_y1": 1,
    "lonely_rev_y1": 8,
    "belonging_y1": 3,
    "close_to_y1": 0,
    "people_help_y1": 4,
    "life_purpose_y1": 3,
    "hope_future_y1": 5,
    "peace_y1": 2,
    "forgive_y1": 2,
    "grateful_y1": 5,
    "expenses_secure_y1": 3,
    "days_exercise_y1": 1,
    "abused_child_y1": 1,
    "outsider_child_y1": 1,
    "emotional_stability_y1": 3.0,
    "life_balance_y1": 2,
    "discriminated_sev_y1": 1
  }'

# Verify all live endpoints (local, Docker, or cloud URL)
python test_service.py --url http://localhost:9696
```

Additional endpoints: `POST /counterfactual`, `POST /predict/batch` (up to 500 records), `GET /atlas`, `GET /model-card`, and interactive OpenAPI docs at `GET /docs`.

---

## 8. Containerization (Docker)

```bash
# Build lean production container (python:3.11-slim, non-root user, HEALTHCHECK)
docker build -t anamnesis:v1 .

# Run locally
docker run -d --rm -p 9696:9696 --name anamnesis-api anamnesis:v1

# Verify inside container
python test_service.py --url http://localhost:9696

# Stop container
docker stop anamnesis-api
```

---

## 9. Cloud Deployment (€0 Free Tier)

### Live Production Endpoint (`€0` Render Free Tier)
- **URL:** [https://anamnesis-observatory.onrender.com/](https://anamnesis-observatory.onrender.com/)
- **Blueprint:** `render.yaml` (`runtime: docker`, `plan: free`, `region: frankfurt`, `healthCheckPath: /health`, `autoDeploy: true`).
- **Smoke check:**
  ```bash
  python test_service.py --url https://anamnesis-observatory.onrender.com
  ```

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/cssaritama/anamnesis)

1. Click **Deploy to Render** above (or connect `cssaritama/anamnesis` in the [Render Dashboard](https://dashboard.render.com/) via **New + → Blueprint**).
2. Render builds `Dockerfile` automatically on the `free` plan with `/health` check and automatic HTTPS.

### Alternative: Google Cloud Run
Complete serverless deployment commands are provided in [deploy/cloudrun.md](deploy/cloudrun.md).

---

## 10. Repository Structure

```text
anamnesis/
├── README.md                          # Executive brief & engineering documentation
├── SPEC.md                            # Result statement, ethics & anti-leakage contract
├── Dockerfile                         # Lean non-root production image with HEALTHCHECK
├── render.yaml                        # 1-click Render free-tier Blueprint
├── Makefile                           # Reproducible workflow automation
├── requirements.txt                   # Pinned dependencies (reproducibility & CI)
├── pyproject.toml                     # Modern Python metadata, deps & ruff config
├── pytest.ini                         # Pytest import & discovery configuration
├── notebook.ipynb                     # 100% executed EDA, modeling & LOCO notebook
├── train.py                           # Standalone CLI training & artifact export script
├── predict.py                         # FastAPI microservice & 4-tab editorial web console
├── test_service.py                    # End-to-end live HTTP smoke verification client
├── .github/workflows/ci.yml           # Automated ruff + pytest + docker-smoke CI workflow
├── deploy/cloudrun.md                 # Alternative Google Cloud Run deployment guide
├── data/processed/
│   ├── anamnesis_panel.parquet        # Cleaned 207,919 × 99 GFS panel (7.94 MB, CC BY 4.0)
│   ├── country_profiles.json          # Weighted 23-country baseline statistics
│   └── atlas_results.json             # Merged country statistics + 23-fold LOCO metrics
├── model/
│   ├── anamnesis_onset.joblib         # Monotonic LightGBM + isotonic + conformal (0.209 MB)
│   ├── anamnesis_recovery.joblib      # Monotonic LightGBM + isotonic + conformal (0.123 MB)
│   └── metadata.json                  # Full audited metrics, ablations, SHAP & SHA-256
├── docs/
│   ├── MODEL_CARD.md                  # Governance, fairness & limitations Model Card
│   ├── ONE_PAGER.md                   # Executive one-page summary
│   ├── INVESTOR_BRIEF.md              # B2B, API/audit, grant paths & honest risk register
│   ├── GFS_codebook_wave2.pdf         # Official Harvard/Gallup Wave 2 codebook (CC BY 4.0)
│   └── figures/                       # 6 editorial 300 DPI PNGs + SVG architecture diagram
├── src/
│   ├── download_data.py               # OSF downloader with SHA-256 integrity verification
│   ├── features.py                    # Codebook recoding, domain indices & leakage guard
│   ├── prepare_data.py                # Builds Parquet panel & aggregate country profiles
│   ├── modeling.py                    # Calibration, split-conformal, cost & native TreeSHAP
│   ├── generate_figures.py            # Editorial 300 DPI visualization generator
│   └── build_notebook.py              # Programmatic notebook builder & headless executor
└── tests/
    ├── test_features.py               # Anti-leakage & codebook decoding tests
    ├── test_modeling.py               # Conformal coverage, calibration & cost tests
    └── test_api.py                    # FastAPI, TreeSHAP additivity & validation tests
```

---

## 11. Project Origin & Evaluation Checklist (ML Zoomcamp 2026)

*Initially built as a capstone submission for **Machine Learning Zoomcamp 2026 (DataTalks.Club)**; designed as a standalone, open-source longitudinal observatory and reference architecture.*

| Criterion | Points | Evidence |
| --- | :---: | --- |
| **1. Problem description** | `2 / 2` | Section 1, [SPEC.md](SPEC.md), [docs/ONE_PAGER.md](docs/ONE_PAGER.md), [docs/INVESTOR_BRIEF.md](docs/INVESTOR_BRIEF.md) |
| **2. Extensive EDA** | `2 / 2` | `notebook.ipynb` Sections 2–4 + Figures 1–2 (attrition, missingness, U-curve paradox, childhood echoes, MI) |
| **3. Model training & tuning** | `3 / 3` | Section 5: 7 models (OHE, native cat., monotonic GBDTs), tuning log, ablations, 5-fold CV, 23-fold LOCO, calibration, conformal, cost curve |
| **4. Exporting notebook to script** | `1 / 1` | Standalone CLI `train.py` reusing `src/features.py` & `src/modeling.py` |
| **5. Reproducibility** | `1 / 1` | Committed `7.94 MB` CC BY 4.0 panel + `src/download_data.py` (SHA-256 verified) + `seed=42` + executed `notebook.ipynb` |
| **6. Model deployment** | `1 / 1` | `predict.py` FastAPI service + 4-tab editorial UI + ROI calculator + monotonic counterfactuals + TreeSHAP + `test_service.py` |
| **7. Dependency & env management** | `2 / 2` | `requirements.txt` + `pyproject.toml` + Section 6 `venv` instructions |
| **8. Containerization** | `2 / 2` | `Dockerfile` (`python:3.11-slim`, `xgboost-cpu==3.2.0`, non-root `anamnesis`, `HEALTHCHECK`): verified in CI `docker-smoke` (**`759 MB`**, **`129.1 MiB RAM`**) |
| **9. Cloud deployment** | `2 / 2` | Live €0 Render service ([anamnesis-observatory.onrender.com](https://anamnesis-observatory.onrender.com/)) via `render.yaml` + [deploy/cloudrun.md](deploy/cloudrun.md) |

---

## 12. Citation & License

- **Code:** [MIT License](LICENSE) — Carlos Saritama, 2026.
- **Data attribution (CC BY 4.0):** Global Flourishing Study (Waves 1 & 2, Non-Sensitive), Harvard University Human Flourishing Program, Baylor University Institute for Studies of Religion, Gallup, and Center for Open Science. Parent DOI: `https://doi.org/10.17605/OSF.IO/3JTZ8` · Documentation DOI: `https://doi.org/10.17605/OSF.IO/C8HBK`.
