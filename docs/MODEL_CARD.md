# ANAMNESIS — Model Card

**Model Version:** `2.0.0`  
**Date:** December 26, 2026  
**Owner:** Carlos Saritama  
**License:** MIT (code) · CC BY 4.0 (underlying Global Flourishing Study data)

---

## 1. Intended Use & Out-of-Scope Uses

### Intended Use
- Population-level research, exploratory policy analysis, and educational demonstration of longitudinal distress transition modeling (`PHQ-4 >= 6`).
- Methodological reference for combining calibrated gradient-boosted trees, split-conformal abstention, exact TreeSHAP attribution, and cross-national Leave-One-Country-Out (LOCO) fairness auditing.

### Explicitly Out of Scope
- **Not a clinical diagnostic or screening instrument.** Do not use predictions to diagnose, treat, deny care, insure, hire, fire, or make high-stakes decisions about any individual.
- **Not causal proof.** Counterfactual slider perturbations measure observational associations inside the trained model, not guaranteed effects of life or policy interventions.
- **No blind cross-national deployment.** As the 23-country LOCO audit demonstrates below, models trained predominantly on other societies suffer severe discrimination and calibration loss in lower-income nations without local recalibration.

---

## 2. Dataset Provenance & Limitations

- **Source:** Global Flourishing Study (GFS), Waves 1 & 2 Non-Sensitive Release (Harvard University Human Flourishing Program, Baylor University, Gallup, Center for Open Science).
- **Parent OSF DOI:** `https://doi.org/10.17605/OSF.IO/3JTZ8`
- **Waves 1 & 2 Documentation DOI:** `https://doi.org/10.17605/OSF.IO/C8HBK`
- **Raw file:** `gfs_all_countries_wave2.csv` (`123,447,801` bytes, SHA-256 `3d2533f99e55fe3f73e3bfed6648304196a003494ed4f5fed36cee2ef0abee47`).
- **Sample:** `207,919` baseline adults (`Y1`), `128,868` Wave-2 completions (`62.0%`), **`125,996`** complete two-wave `PHQ-4` pairs across **23 countries and territories**.
- **Attrition bias:** Baseline mean age of Wave-2 completers is **`49.01` years** vs. **`40.54` years** for dropouts (`+8.5` years). Country retention ranges from **`90.5%` (China)** and **`84.2%` (United States)** to **`23.5%` (Hong Kong)** and **`32.4%` (Brazil)**.
- **Item omission:** **Israel** legitimately omitted the `ABUSED_Y1` item. It is preserved as `NaN` in data, models, and API (`abused_child_rate: null` in Atlas) — never imputed as `0`.
- **Self-report & cultural response bias:** Survey items rely on self-reporting and cross-cultural translation; baseline prevalence varies dramatically (e.g., `PHQ-4 >= 6` onset `4.6%` weighted in Poland vs. `39.3%` weighted in Nigeria).

---

## 3. Model Specifications

| Dimension | Model A: Distress Onset (`Y1 < 6 → Y2 ≥ 6`) | Model B: Distress Recovery (`Y1 ≥ 6 → Y2 < 6`) |
| --- | --- | --- |
| **Cohort size** | `99,753` (`12.81%` event rate) | `26,243` (`46.18%` event rate) |
| **Train / Val / Test** | `59,851 / 19,951 / 19,951` | `15,745 / 5,249 / 5,249` |
| **Selected architecture** | `LightGBM_monotonic` (`0.209 MB`) | `LightGBM_monotonic` (`0.123 MB`) |
| **Categorical handling** | Native `pd.CategoricalDtype` on `country_code` | Native `pd.CategoricalDtype` on `country_code` |
| **Monotonicity** | Domain-signed constraints (`age`, `country_code` free) | Inverted domain-signed constraints (`age`, `country_code` free) |
| **Features** | 22 baseline (`_Y1`) inputs (zero `_Y2` leakage) | 22 baseline (`_Y1`) inputs (zero `_Y2` leakage) |
| **Calibration method** | Isotonic (fit on val only, parsimonious gate) | Isotonic (fit on val only, parsimonious gate) |
| **Conformal target** | Split-conformal `α = 0.10` (`90%` coverage) | Split-conformal `α = 0.10` (`90%` coverage) |
| **Cost parameters** | `C_FN = 5.0`, `C_FP = 1.0` (`τ* = 0.1350`) | `C_FN = 2.0`, `C_FP = 1.0` (`τ* = 0.2900`) |

---

## 4. Empirical Evaluation (Untouched Held-Out Test Set)

| Metric | Onset (`N = 19,951`) | Recovery (`N = 5,249`) |
| --- | :---: | :---: |
| **5-Fold CV ROC-AUC** | `0.8034 ± 0.0056` | `0.6766 ± 0.0038` |
| **Test ROC-AUC (raw → calibrated)** | `0.8042` → **`0.8035`** | `0.6799` → **`0.6789`** |
| **Test Symptom-only LR baseline** | `0.7148` (`+0.0887` gain) | `0.6502` (`+0.0287` gain) |
| **Test PR-AUC (raw → calibrated)** | `0.3438` → `0.3344` (base `0.1281`) | `0.6280` → `0.6154` (base `0.4618`) |
| **Test Brier Score (raw → calibrated)** | `0.0959` → `0.0959` | `0.2230` → `0.2235` |
| **Test Log-Loss (raw → calibrated)** | `0.3134` → `0.3150` | `0.6352` → `0.6411` |
| **Test ECE (10 bins, raw → calibrated)** | `0.0057` → **`0.0054`** | `0.0213` → `0.0203` |
| **Conformal empirical coverage** | **`90.26%`** (target `90.0%`) | **`90.74%`** (target `90.0%`) |
| **Conformal abstention rate** | `7.6%` | **`64.3%`** *(high epistemic humility)* |
| **TP / FP / FN / TN @ `τ*`** | `1,953 / 5,090 / 603 / 12,305` | `2,128 / 1,889 / 296 / 936` |
| **Recall / Precision @ `τ*`** | `76.4%` / `27.7%` | `87.8%` / `53.0%` |
| **False-alarm share among flagged** | **`72.3%`** (`5,090 / 7,043`) | `47.0%` (`1,889 / 4,017`) |
| **Cost / 1,000 (`τ = 0.50 → τ*`)** | `638.8 → 406.2` (`-36.4%`) | `595.7 → 472.7` (`-20.7%`) |

*Note on Recovery abstention & calibration:* Because human recovery is heavily influenced by unmeasured Year-2 life events (therapy, bereavement, economic shifts), the split-conformal layer properly abstains on `64.3%` of distressed cases rather than issuing overconfident labels. Isotonic calibration improved validation Brier (`Onset 0.0959 → 0.0953`; `Recovery 0.2228 → 0.2212`) and reduced test ECE slightly on both tasks, while modestly trading off raw PR-AUC and log-loss due to piecewise-constant step ties on held-out data — both raw and calibrated test metrics are reported transparently above.

*Note on false-alarm economics:* Screening at `76.4%` recall on a `12.8%` base-rate Onset event naturally flags `72.3%` false positives among contacted adults at `τ* = 0.1350`. Flagged outputs must only trigger low-cost, supportive outreach (never punitive, exclusionary, or clinical decisions).

---

## 5. Cross-Cultural Transfer & Fairness Audit (23-Fold LOCO)

Universal (country-free) LightGBM models trained on 22 countries and tested on the unseen 23rd country expose a sharp transfer gap:

- **Onset LOCO:** mean ROC-AUC **`0.6944`** (`min 0.5337` Nigeria · `max 0.8334` United Kingdom).
  - **Strongest transfer (high-income):** United Kingdom (`0.8334`, gap `-0.007`), United States (`0.8235`, gap `+0.022`), Sweden (`0.8175`, gap `+0.007`), Australia (`0.7848`, gap `+0.006`), Hong Kong (`0.7747`, gap `+0.035`).
  - **Weakest transfer (Global South blind spot):** Nigeria (`0.5337`, obs `36.9%` vs. pred `23.1%`, gap **`-13.8 pp`**), South Africa (`0.5535`, gap **`-9.2 pp`**), India (`0.5689`, gap **`-7.5 pp`**), Tanzania (`0.5797`, gap **`-7.8 pp`**), Kenya (`0.5874`, gap `+1.6 pp`).
- **Recovery LOCO:** mean ROC-AUC **`0.6525`** (`min 0.5603` Nigeria · `max 0.7365` United Kingdom); notable calibration shift in **China** (observed recovery `71.2%` vs. predicted `40.3%`, gap **`-30.9 pp`**).

**Implication:** A global psychological risk model trained primarily on high-income data **cannot** be ethically deployed into lower-income or culturally distinct settings without local baseline calibration, culturally valid instruments, and human oversight.

---

## 6. Categorical Encoding & Monotonicity Resolution (v2)

Version 1 passed `country_code` as an integer identifier to tree and linear models, artificially disadvantaging linear baselines (`0.7679` Onset val AUC) and allowing non-monotonic noise reversals in counterfactual sliders. Version 2 resolves both cleanly:
- **Proper categorical encoding:** `OneHotEncoder` for `LogisticRegression` (`0.7982` Onset / `0.6786` Recovery val AUC) and `RandomForest` (`0.8002` / `0.6788`), native `categorical_features` for `HistGradientBoosting`, and `pd.CategoricalDtype` for `LightGBM` and `XGBoost`.
- **Monotonicity constraints:** Domain-justified directions (`+1`/`-1` on psychological risk/protective items, `0` on `age` and `country_code`) guarantee that “What if…” improvements (e.g., lower loneliness, stronger belonging) never move predicted distress risk in the wrong direction — at only `-0.0015` / `-0.0017` val ROC-AUC vs. unconstrained tuned trees.
- **Country-free check:** `serving_21_universal_lgb` (`0.7895` Onset / `0.6702` Recovery val AUC) and `structural_no_symptoms_lgb` (`0.7830` / `0.6665`) confirm strong signal completely independent of `country_code`.

---

## 7. Privacy & Crisis Resources

The deployed FastAPI console is **stateless** — no user inputs, cookies, or identifiers are stored or logged. For anyone experiencing psychological distress, free confidential resources worldwide are listed at [findahelpline.com](https://findahelpline.com/).
