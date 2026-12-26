"""Build and headlessly execute the publication-grade research notebook (`notebook.ipynb`)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebook.ipynb"


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }

    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell

    cells = [
        md(
            "# ANAMNESIS — Longitudinal Prediction of Human Distress Onset & Recovery\n\n"
            "**Dataset:** Global Flourishing Study, Waves 1 & 2 (Non-Sensitive, CC BY 4.0)  \n"
            "**Sources:** Harvard University Human Flourishing Program · Baylor University · Gallup · Center for Open Science  \n"
            "**DOIs:** [10.17605/OSF.IO/3JTZ8](https://doi.org/10.17605/OSF.IO/3JTZ8) · [10.17605/OSF.IO/C8HBK](https://doi.org/10.17605/OSF.IO/C8HBK)  \n\n"
            "---\n\n"
            "### Scientific Question\n"
            "Across **207,919 adults in 23 countries and territories** (`N = 125,996` complete two-wave PHQ-4 pairs), "
            "can baseline Year-1 psychological, relational, existential, behavioral, and childhood signals predict:\n"
            "1. **Onset (`Y1 < 6 → Y2 ≥ 6`):** Who silently crosses into moderate-to-severe distress 12 months later?\n"
            "2. **Recovery (`Y1 ≥ 6 → Y2 < 6`):** Among those already distressed, what distinguishes recovery from persistence?\n\n"
            "> **Ethical boundary:** Outputs are observational population-level transition probabilities, **not clinical diagnoses**."
        ),
        code(
            "import json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n"
            "from sklearn.feature_selection import mutual_info_classif\n\n"
            "from src.features import (\n"
            "    SERVING_FEATURES, STRUCTURAL_ONLY_FEATURES, SYMPTOM_ONLY_FEATURES,\n"
            "    assert_no_leakage, get_transition_cohort\n"
            ")\n\n"
            "panel = pd.read_parquet('data/processed/anamnesis_panel.parquet')\n"
            "meta = json.loads(Path('model/metadata.json').read_text(encoding='utf-8'))\n"
            "atlas = json.loads(Path('data/processed/atlas_results.json').read_text(encoding='utf-8'))\n"
            "print(f'Panel shape: {panel.shape[0]:,} rows x {panel.shape[1]} columns')\n"
            "print(f'Completed Wave 2: {(panel[\"completed_y2\"]==1).sum():,} ({(panel[\"completed_y2\"]==1).mean()*100:.1f}%)')\n"
            "print(f'Countries/territories: {panel[\"country\"].nunique()}')"
        ),
        md(
            "## 1. Codebook-Verified Cleaning & Anti-Leakage Gate\n\n"
            "Every numeric range and reverse-coding matches `docs/GFS_codebook_wave2.pdf` verbatim:\n"
            "- Blank strings `' '`, `-98/-998` (skipped), `98/998` (DK), and `99/999` (Refused) are decoded to `NaN`.\n"
            "- `DEPRESSED`, `INTEREST`, `FEEL_ANXIOUS`, `CONTROL_WORRY` are reverse-coded (`4 - x` → `0..3`) into clinical `PHQ-2`, `GAD-2`, and `PHQ-4` (`0..12`).\n"
            "- `LONELY` is reversed (`10 - x`) so higher values indicate greater loneliness burden.\n"
            "- `assert_no_leakage()` enforces that **zero Wave-2, weight, or target columns** enter feature matrices."
        ),
        code(
            "for name, cols in [\n"
            "    ('SYMPTOM_ONLY', SYMPTOM_ONLY_FEATURES),\n"
            "    ('STRUCTURAL_ONLY', STRUCTURAL_ONLY_FEATURES),\n"
            "    ('SERVING_22', SERVING_FEATURES),\n"
            "]:\n"
            "    assert_no_leakage(cols)\n"
            "    print(f'[PASS] Zero leakage in {name} ({len(cols)} features)')\n\n"
            "onset_df, onset_y = get_transition_cohort(panel, 'onset')\n"
            "rec_df, rec_y = get_transition_cohort(panel, 'recovery')\n"
            "print(f'\\nOnset cohort   : N={len(onset_df):,} | event rate={onset_y.mean()*100:.2f}%')\n"
            "print(f'Recovery cohort: N={len(rec_df):,} | event rate={rec_y.mean()*100:.2f}%')"
        ),
        md("## 2. Extensive EDA — Missingness, Ranges & Attrition Bias Audit"),
        code(
            "# Key baseline summary statistics (ranges & missingness)\n"
            "eda_cols = SERVING_FEATURES\n"
            "summary = pd.DataFrame({\n"
            "    'missing_pct': (panel[eda_cols].isna().mean() * 100).round(2),\n"
            "    'min': panel[eda_cols].min().round(2),\n"
            "    'median': panel[eda_cols].median().round(2),\n"
            "    'mean': panel[eda_cols].mean().round(2),\n"
            "    'max': panel[eda_cols].max().round(2),\n"
            "})\n"
            "display(summary)\n\n"
            "# Attrition bias: Year-1 characteristics of Wave-2 completers vs dropouts\n"
            "comp = panel[panel['completed_y2'] == 1]\n"
            "drop = panel[panel['completed_y2'] == 0]\n"
            "attr = pd.DataFrame({\n"
            "    'completed_y2_mean': comp[['age','phq4_y1','life_sat_y1','life_purpose_y1','lonely_rev_y1','mental_health_y1']].mean().round(2),\n"
            "    'dropped_out_mean': drop[['age','phq4_y1','life_sat_y1','life_purpose_y1','lonely_rev_y1','mental_health_y1']].mean().round(2),\n"
            "})\n"
            "attr['diff'] = (attr['completed_y2_mean'] - attr['dropped_out_mean']).round(2)\n"
            "print('\\n=== ATTRITION BIAS AUDIT (Y1 baseline: completed Y2 vs dropped) ===')\n"
            "display(attr)"
        ),
        md(
            "## 3. Cross-National Discovery: The Fractured U-Curve & Childhood Echoes\n\n"
            "Weighted Year-1 estimates across all 23 nations confirm the generational divide reported in the GFS literature. "
            "Note that **Israel** legitimately omitted `ABUSED_Y1` (preserved as `NaN` — never imputed as zero)."
        ),
        code(
            "atlas_df = pd.DataFrame(atlas['countries'])[\n"
            "    ['country','income_group','n_panel','distress_y1_rate','onset_rate','recovery_rate',\n"
            "     'youth_life_sat_y1','older_life_sat_y1','youth_vs_older_gap','loneliness_y1_mean','purpose_y1_mean','abused_child_rate']\n"
            "].sort_values('youth_vs_older_gap')\n"
            "display(atlas_df.reset_index(drop=True))\n"
            "display(Image(filename='docs/figures/fig1_youth_paradox_atlas.png'))\n"
            "display(Image(filename='docs/figures/fig2_childhood_and_transitions.png'))"
        ),
        md("## 4. Feature Relevance — Correlations & Mutual Information (Training Signals)"),
        code(
            "num_feats = [f for f in SERVING_FEATURES if f != 'country_code']\n"
            "X_mi = onset_df[num_feats].fillna(onset_df[num_feats].median()).sample(n=15000, random_state=42)\n"
            "y_mi = onset_y.loc[X_mi.index]\n"
            "mi = mutual_info_classif(X_mi, y_mi, random_state=42)\n"
            "corr_on = onset_df[num_feats].corrwith(onset_y).round(3)\n"
            "corr_rc = rec_df[num_feats].corrwith(rec_y).round(3)\n"
            "rel = pd.DataFrame({\n"
            "    'mi_onset': pd.Series(mi, index=num_feats).round(4),\n"
            "    'pearson_onset': corr_on,\n"
            "    'pearson_recovery': corr_rc,\n"
            "}).sort_values('mi_onset', ascending=False)\n"
            "display(rel)"
        ),
        md(
            "## 5. Multi-Family Model Benchmarking, Hyperparameter Tuning & Signal Ablations\n\n"
            "All models are trained by `train.py` with a stratified `60/20/20` split (`country × target`, `seed=42`). "
            "Below we load the verified outputs from `model/metadata.json` — zero duplicate or stale numbers."
        ),
        code(
            "for task in ['onset', 'recovery']:\n"
            "    t = meta['tasks'][task]\n"
            "    print(f'\\n=== {task.upper()} · VALIDATION MODEL BENCHMARK (winner: {t[\"winner_model\"]}) ===')\n"
            "    display(pd.DataFrame(t['benchmark_val']).T)\n"
            "    print(f'=== {task.upper()} · SIGNAL ABLATION STUDY ===')\n"
            "    display(pd.DataFrame(t['ablations_val']).T)\n"
            "    print(f'=== {task.upper()} · TUNING LOG (LightGBM & XGBoost) ===')\n"
            "    tdf = pd.DataFrame([{'family': r['family'], **{k: v for k, v in r.items() if k not in {'family','params'}}, **r['params']} for r in t['tuning_log']])\n"
            "    display(tdf.sort_values('log_loss').head(8))\n"
            "display(Image(filename='docs/figures/fig3_ablation_and_benchmark.png'))"
        ),
        md("## 6. 5-Fold Stratified Cross-Validation & Untouched Test Set Results"),
        code(
            "for task in ['onset', 'recovery']:\n"
            "    t = meta['tasks'][task]\n"
            "    print(f'\\n=== {task.upper()} · 5-FOLD STRATIFIED CV ===')\n"
            "    display(pd.DataFrame(t['cv_5fold']['folds']))\n"
            "    print(f'Mean ROC-AUC: {t[\"cv_5fold\"][\"roc_auc_mean\"]:.4f} +/- {t[\"cv_5fold\"][\"roc_auc_std\"]:.4f}')\n"
            "    print(f'Untouched Test (cal={t[\"calibration_method\"]}):', t['test_metrics_calibrated'])\n"
            "    print(f'vs Symptom-only LR Test Baseline:', t['test_symptom_only_lr_baseline'])\n"
            "    print(f'Split-Conformal (alpha=0.10):', t['conformal_test'])\n"
            "    print(f'Confusion @ tau*={t[\"decision_threshold\"]}:', t['test_confusion'])\n"
            "display(Image(filename='docs/figures/fig4_calibration_conformal_cost.png'))"
        ),
        md(
            "## 7. Exact Native TreeSHAP Drivers & 23-Country Leave-One-Country-Out (LOCO)\n\n"
            "The LOCO audit trains strictly on universal (country-free) features across 22 nations and predicts on the unseen 23rd nation."
        ),
        code(
            "print('=== 23-COUNTRY LOCO TRANSFER AUDIT (ONSET) ===')\n"
            "display(pd.DataFrame(meta['tasks']['onset']['loco_23_countries']).sort_values('roc_auc', ascending=False).reset_index(drop=True))\n"
            "print('=== 23-COUNTRY LOCO TRANSFER AUDIT (RECOVERY) ===')\n"
            "display(pd.DataFrame(meta['tasks']['recovery']['loco_23_countries']).sort_values('roc_auc', ascending=False).reset_index(drop=True))\n"
            "display(Image(filename='docs/figures/fig5_shap_and_loco_23countries.png'))"
        ),
        md(
            "## 8. Key Findings & Honest Limitations\n\n"
            "1. **Beyond persistence:** Non-symptom structural, relational, existential, and childhood features alone carry substantial predictive signal for both 12-month onset and recovery.\n"
            "2. **Distilled serving parity:** The 22-feature serving model powering *The Mirror* closely approaches the 76-feature research ceiling, so every slider in the deployed web app corresponds directly to a real model input.\n"
            "3. **Cross-cultural reality:** Relative *ranking* (ROC-AUC) transfers steadily across unseen countries, while *baseline prevalence* shifts sharply across societies (e.g., Poland vs. Nigeria) — underscoring why local recalibration is mandatory before any real-world deployment.\n"
            "4. **Observational humility:** Survey self-reports, differential attrition (younger adults drop out more), and missing cultural items (Israel `ABUSED_Y1`) mean these patterns represent **risk associations, not causal treatment guarantees**.\n"
            "5. **Reproducibility:** Run `python src/download_data.py && python -m src.prepare_data && python train.py && python -m src.generate_figures` to reproduce every number and chart identically (`seed = 42`)."
        ),
    ]

    nb.cells = cells
    return nb


def main() -> None:
    nb = build_notebook()
    nbf.write(nb, NB_PATH)
    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbf.write(nb, NB_PATH)
    print(f"[ok] Built and executed {NB_PATH} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
