"""Generate editorial-grade 300 DPI publication figures for ANAMNESIS.

Palette (Harvard Public Health / Financial Times inspired):
  Background : #FAF9F6 (warm alabaster)
  Ink        : #14212B (deep mineral)
  Muted      : #5B6770 (cool slate)
  Grid       : #E6E2DC (soft parchment)
  Onset/Risk : #B84A39 (terracotta)
  Recovery   : #1F6E6C (deep teal)
  Uncertain  : #C68B2C (warm ochre)
  Accent     : #314E6E (steel blue)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = ROOT / "data" / "processed" / "anamnesis_panel.parquet"
META_PATH = ROOT / "model" / "metadata.json"
ATLAS_PATH = ROOT / "data" / "processed" / "atlas_results.json"
FIG_DIR = ROOT / "docs" / "figures"

BG = "#FAF9F6"
PANEL_BG = "#FFFFFF"
INK = "#14212B"
MUTED = "#5B6770"
GRID = "#E6E2DC"
RISK = "#B84A39"
TEAL = "#1F6E6C"
OCHRE = "#C68B2C"
STEEL = "#314E6E"

FEATURE_LABELS = {
    "age": "Age (years)",
    "country_code": "Country baseline context",
    "phq4_y1": "Baseline PHQ-4 distress (0-12)",
    "mental_health_y1": "Self-rated mental health (0-10)",
    "suffering_sev_y1": "Overall suffering severity (0-3)",
    "bodily_pain_sev_y1": "Bodily pain (past 4 wks, 0-3)",
    "lonely_rev_y1": "Loneliness burden (0-10)",
    "belonging_y1": "Sense of belonging (0-10)",
    "close_to_y1": "One close confidant (0/1)",
    "people_help_y1": "People who help in trouble (0-10)",
    "life_purpose_y1": "Understands life purpose (0-10)",
    "hope_future_y1": "Hope for the future (0-10)",
    "peace_y1": "Inner peace (1-4)",
    "forgive_y1": "Forgiveness frequency (1-4)",
    "grateful_y1": "Gratitude (0-10)",
    "expenses_secure_y1": "Monthly expense security (0-10)",
    "days_exercise_y1": "Exercise days / week (0-7)",
    "abused_child_y1": "Childhood abuse (0/1)",
    "outsider_child_y1": "Felt outsider in family (0/1)",
    "emotional_stability_y1": "Emotional stability (TIPI 1-7)",
    "life_balance_y1": "Life balance (1-4)",
    "discriminated_sev_y1": "Perceived discrimination (0-3)",
}

SOURCE_NOTE = (
    "Source: Global Flourishing Study, Waves 1 & 2 (Harvard, Baylor, Gallup, COS; CC BY 4.0)  |  "
    "Observational data; not clinical diagnoses."
)


def _setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.9,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "text.color": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "figure.dpi": 150,
    })


def _footer(fig: plt.Figure, text: str = SOURCE_NOTE) -> None:
    fig.text(0.03, 0.015, text, fontsize=7.5, color=MUTED, ha="left", va="bottom")


def render_architecture_diagram() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    ax.text(2.0, 30.8, "ANAMNESIS  ·  Longitudinal Decision Architecture", fontsize=15, fontweight="bold", color=INK)
    ax.text(2.0, 28.1, "End-to-end pipeline from 207,919 real lives (23 countries) to calibrated, abstention-aware inference at €0 cloud cost", fontsize=9.2, color=MUTED)

    stages = [
        (2, 13.5, "1. DATA SOURCE", "GFS Waves 1 & 2\n207,919 adults\n23 countries · CC BY 4.0\nOSF SHA-256 verified", STEEL),
        (17.5, 13.5, "2. FEATURE WALL", "Strict _Y1 baseline\nZero _Y2 leakage\nCodebook sentinel\ndecoding (pytest gate)", "#2D3E50"),
        (33, 14.5, "3. DUAL COHORTS", "PHQ-4 >= 6 screen\nOnset (Y1 < 6)\nRecovery (Y1 >= 6)\n60/20/20 stratified", "#3B4F5E"),
        (49.5, 14.5, "4. MODEL & AUDIT", "7 models · Monotonic\n5-fold CV + 23-fold\nLeave-One-Country-Out\nNative TreeSHAP", TEAL),
        (66, 14.5, "5. TRUST LAYER", "Isotonic / Platt cal.\nSplit-Conformal (90%)\nABSTAIN when unsure\nCost-optimal τ*", OCHRE),
        (82.5, 15.5, "6. PRODUCTION", "FastAPI :9696 + Docker\nThe Mirror · Atlas\nModel Card · Batch API\nRender €0 · Stateless", RISK),
    ]

    for x, w, title, body, color in stages:
        card = FancyBboxPatch(
            (x, 8.2), w, 16.5,
            boxstyle="round,pad=0.35,rounding_size=1.0",
            facecolor=PANEL_BG, edgecolor=color, linewidth=1.8,
        )
        ax.add_patch(card)
        bar = FancyBboxPatch(
            (x, 21.1), w, 3.6,
            boxstyle="round,pad=0.1,rounding_size=0.7",
            facecolor=color, edgecolor="none",
        )
        ax.add_patch(bar)
        ax.text(x + w / 2, 22.9, title, fontsize=7.6, fontweight="bold", color="#FFFFFF", ha="center", va="center")
        ax.text(x + w / 2, 14.7, body, fontsize=7.8, color=INK, ha="center", va="center", linespacing=1.55)

    for x_arrow in [15.85, 31.35, 47.85, 64.35, 80.85]:
        ax.annotate(
            "", xy=(x_arrow + 1.5, 16.4), xytext=(x_arrow - 0.1, 16.4),
            arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.6, "mutation_scale": 13},
        )

    # Bottom governance ribbon
    rib = FancyBboxPatch(
        (2, 2.3), 96, 3.8,
        boxstyle="round,pad=0.2,rounding_size=0.6",
        facecolor="#EFECE6", edgecolor=GRID, linewidth=1.0,
    )
    ax.add_patch(rib)
    ax.text(
        50, 4.2,
        "ETHICAL & OPERATIONAL INVARIANTS   ·   Stateless privacy (zero inputs stored)   ·   "
        "Non-clinical research framing   ·   Exact Shapley additivity   ·   Reproducible seed = 42",
        fontsize=8.0, color=INK, ha="center", va="center", fontweight="bold",
    )

    out_png = FIG_DIR / "system_architecture.png"
    out_svg = FIG_DIR / "system_architecture.svg"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(out_svg, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def render_fig1_youth_paradox(atlas: dict) -> None:
    rows = [r for r in atlas["countries"] if r["youth_vs_older_gap"] is not None]
    rows.sort(key=lambda r: r["youth_vs_older_gap"])

    names = [r["country"] for r in rows]
    youth = [r["youth_life_sat_y1"] for r in rows]
    older = [r["older_life_sat_y1"] for r in rows]
    gaps = [r["youth_vs_older_gap"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 8.2), gridspec_kw={"width_ratios": [2.25, 1.0]}, sharey=True
    )
    y = np.arange(len(names))

    # Dumbbell plot
    for i in range(len(names)):
        color = RISK if gaps[i] < 0 else TEAL
        ax1.plot([youth[i], older[i]], [y[i], y[i]], color=color, lw=2.3, alpha=0.8, zorder=2)
    ax1.scatter(youth, y, s=58, color=RISK, zorder=4, label="Young adults (ages 18–29)")
    ax1.scatter(older, y, s=58, color=STEEL, zorder=4, label="Older adults (ages 60+)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.0)
    ax1.set_xlim(3.8, 8.9)
    ax1.set_xlabel("Weighted mean life satisfaction (0 = Not at all · 10 = Completely)")
    ax1.set_title("Life satisfaction gap by age (Year 1, weighted)", loc="left", pad=12)
    ax1.grid(axis="x", linestyle="--", alpha=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor=PANEL_BG, edgecolor=GRID, fontsize=8.4)

    # Gap bar chart
    colors = [RISK if g < 0 else TEAL for g in gaps]
    ax2.barh(y, gaps, color=colors, height=0.58, alpha=0.88)
    ax2.axvline(0, color=INK, lw=1.0)
    for i, g in enumerate(gaps):
        offset = -0.05 if g < 0 else 0.05
        ha = "right" if g < 0 else "left"
        ax2.text(g + offset, y[i], f"{g:+.2f}", va="center", ha=ha, fontsize=7.8, color=INK, fontweight="bold")
    ax2.set_xlim(-2.05, 1.55)
    ax2.set_xlabel("Gap: Youth minus Older")
    ax2.set_title("Youth deficit vs. advantage", loc="left", pad=12)
    ax2.grid(axis="x", linestyle="--", alpha=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "The Fractured U-Curve: Where Young Adults Report Lower Life Satisfaction Than Elders",
        x=0.03, y=0.978, ha="left", fontsize=14.5, fontweight="bold", color=INK,
    )
    fig.text(
        0.03, 0.935,
        "In 14 of 23 countries, ages 18–29 score below ages 60+ — led by Hong Kong (-1.51), United States (-1.40), Australia (-1.33), and Sweden (-1.33).",
        fontsize=9.3, color=MUTED,
    )
    _footer(fig)
    fig.tight_layout(rect=[0.01, 0.04, 0.99, 0.915])
    fig.savefig(FIG_DIR / "fig1_youth_paradox_atlas.png", dpi=300)
    plt.close(fig)


def render_fig2_childhood_and_transitions(panel: pd.DataFrame) -> None:
    valid = panel[
        (panel["completed_y2"] == 1) & panel["distressed_y1"].notna() & panel["distressed_y2"].notna()
    ].copy()
    onset_c = valid[valid["distressed_y1"] == 0.0]
    rec_c = valid[valid["distressed_y1"] == 1.0]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.9))

    # Panel A: Childhood abuse & outsider imprint on Onset and Recovery
    ax = axes[0]
    labels = ["No abuse\nin childhood", "Abused\nin childhood", "Not outsider\nin family", "Felt outsider\nin family"]
    onset_rates = [
        onset_c[onset_c["abused_child_y1"] == 0]["distressed_y2"].mean() * 100,
        onset_c[onset_c["abused_child_y1"] == 1]["distressed_y2"].mean() * 100,
        onset_c[onset_c["outsider_child_y1"] == 0]["distressed_y2"].mean() * 100,
        onset_c[onset_c["outsider_child_y1"] == 1]["distressed_y2"].mean() * 100,
    ]
    rec_rates = [
        (1 - rec_c[rec_c["abused_child_y1"] == 0]["distressed_y2"].mean()) * 100,
        (1 - rec_c[rec_c["abused_child_y1"] == 1]["distressed_y2"].mean()) * 100,
        (1 - rec_c[rec_c["outsider_child_y1"] == 0]["distressed_y2"].mean()) * 100,
        (1 - rec_c[rec_c["outsider_child_y1"] == 1]["distressed_y2"].mean()) * 100,
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, onset_rates, width=w, color=RISK, label="12-mo Distress Onset %")
    b2 = ax.bar(x + w / 2, rec_rates, width=w, color=TEAL, label="12-mo Recovery %")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 62)
    ax.set_title("A. Echoes of childhood in Y1 -> Y2", loc="left", pad=10)
    ax.set_ylabel("Transition rate (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.6, frameon=True, facecolor=PANEL_BG, edgecolor=GRID, loc="upper left")

    # Panel B: Loneliness burden vs 12-month Distress Onset & Recovery
    ax = axes[1]
    bins = np.arange(0, 11)
    on_lon = [onset_c[onset_c["lonely_rev_y1"] == v]["distressed_y2"].mean() * 100 for v in bins]
    rc_lon = [(1 - rec_c[rec_c["lonely_rev_y1"] == v]["distressed_y2"].mean()) * 100 for v in bins]
    ax.plot(bins, on_lon, marker="o", color=RISK, lw=2.3, label="Onset % (Y1 < 6 -> Y2 >= 6)")
    ax.plot(bins, rc_lon, marker="s", color=TEAL, lw=2.3, label="Recovery % (Y1 >= 6 -> Y2 < 6)")
    ax.set_xlabel("Baseline loneliness burden (0 = Never · 10 = Always)")
    ax.set_ylabel("12-month transition rate (%)")
    ax.set_ylim(0, 72)
    ax.set_xticks(bins)
    ax.set_title("B. Loneliness & 12-month trajectories", loc="left", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.6, frameon=True, facecolor=PANEL_BG, edgecolor=GRID, loc="upper right")

    # Panel C: Transition count matrix + attrition age note
    ax = axes[2]
    stay_ok = int(((valid["distressed_y1"] == 0) & (valid["distressed_y2"] == 0)).sum())
    onset_n = int(((valid["distressed_y1"] == 0) & (valid["distressed_y2"] == 1)).sum())
    recov_n = int(((valid["distressed_y1"] == 1) & (valid["distressed_y2"] == 0)).sum())
    stay_ds = int(((valid["distressed_y1"] == 1) & (valid["distressed_y2"] == 1)).sum())
    mat = np.array([
        [stay_ok / (stay_ok + onset_n) * 100, onset_n / (stay_ok + onset_n) * 100],
        [recov_n / (recov_n + stay_ds) * 100, stay_ds / (recov_n + stay_ds) * 100],
    ])
    counts = np.array([[stay_ok, onset_n], [recov_n, stay_ds]])
    ax.imshow(mat, cmap="PuBuGn", vmin=0, vmax=100, aspect="auto")
    for r in range(2):
        for c in range(2):
            txt_color = "#FFFFFF" if mat[r, c] > 58 else INK
            ax.text(c, r, f"{mat[r, c]:.1f}%\n(n={counts[r, c]:,})", ha="center", va="center", color=txt_color, fontsize=9.2, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Y2: Non-distressed\n(PHQ-4 < 6)", "Y2: Distressed\n(PHQ-4 >= 6)"], fontsize=8.4)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Y1: PHQ-4 < 6", "Y1: PHQ-4 >= 6"], fontsize=8.4)
    ax.set_title("C. Year 1 -> Year 2 transition matrix", loc="left", pad=10)
    comp_age = panel.loc[panel["completed_y2"] == 1, "age"].mean()
    drop_age = panel.loc[panel["completed_y2"] == 0, "age"].mean()
    ax.text(0.5, -0.25, f"Attrition check: mean Y1 age completed={comp_age:.1f} vs. dropped={drop_age:.1f} yrs", transform=ax.transAxes, ha="center", fontsize=7.6, color=MUTED)

    fig.suptitle(
        "Empirical Signatures of Suffering & Recovery (N = 125,996 Longitudinal Pairs)",
        x=0.03, y=0.98, ha="left", fontsize=14, fontweight="bold", color=INK,
    )
    _footer(fig)
    fig.tight_layout(rect=[0.01, 0.05, 0.99, 0.93])
    fig.savefig(FIG_DIR / "fig2_childhood_and_transitions.png", dpi=300)
    plt.close(fig)


def render_fig3_ablation_and_benchmark(meta: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.7), sharey=False)

    # Panel A: Model family benchmark (Validation ROC-AUC)
    ax = axes[0]
    families = [
        "LogisticRegression", "RandomForest", "HistGradientBoosting",
        "XGBoost_monotonic", "LightGBM_monotonic", "XGBoost_tuned", "LightGBM_tuned",
    ]
    f_labels = [
        "Logistic Reg. (OHE)", "Random Forest (OHE)", "HistGBDT (cat.)",
        "XGBoost (mono)", "LightGBM (mono)", "XGBoost (tuned)", "LightGBM (tuned)",
    ]
    families = [f for f in families if f in meta["tasks"]["onset"]["benchmark_val"]]
    f_labels = f_labels[:len(families)]
    on_vals = [meta["tasks"]["onset"]["benchmark_val"][f]["roc_auc"] for f in families]
    rc_vals = [meta["tasks"]["recovery"]["benchmark_val"][f]["roc_auc"] for f in families]
    y = np.arange(len(families))
    h = 0.36
    b1 = ax.barh(y + h / 2, on_vals, height=h, color=RISK, label="Onset (Y1 < 6 -> Y2 >= 6)")
    b2 = ax.barh(y - h / 2, rc_vals, height=h, color=TEAL, label="Recovery (Y1 >= 6 -> Y2 < 6)")
    for bars in (b1, b2):
        for rect in bars:
            v = rect.get_width()
            ax.text(v + 0.002, rect.get_y() + rect.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.6, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(f_labels, fontsize=8.8)
    ax.set_xlim(0.62, max(max(on_vals), max(rc_vals)) + 0.048)
    ax.set_xlabel("Validation ROC-AUC (distilled 22-feature serving schema)")
    ax.set_title("A. Multi-family model benchmark", loc="left", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.0, frameon=True, facecolor=PANEL_BG, edgecolor=GRID,
              loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2)

    # Panel B: Scientific ablation (proves genuine signal beyond symptoms)
    ax = axes[1]
    ab_keys = ["symptom_only_lr", "structural_no_symptoms_lgb", "serving_21_universal_lgb", "serving_22_country_aware", "full_76_features_lgb"]
    ab_labels = [
        "Symptom-only baseline\n(4 PHQ/GAD/MH items)",
        "Structural-only (no\nsymptoms, no country)",
        "Serving-21 universal\n(no country code)",
        "Serving-22 UI model\n(country-aware)",
        "Full-76 research\n(all Y1 domains)",
    ]
    on_ab = [meta["tasks"]["onset"]["ablations_val"][k]["roc_auc"] for k in ab_keys]
    rc_ab = [meta["tasks"]["recovery"]["ablations_val"][k]["roc_auc"] for k in ab_keys]
    ya = np.arange(len(ab_keys))
    b1 = ax.barh(ya + h / 2, on_ab, height=h, color=RISK, alpha=0.92, label="Onset")
    b2 = ax.barh(ya - h / 2, rc_ab, height=h, color=TEAL, alpha=0.92, label="Recovery")
    for bars in (b1, b2):
        for rect in bars:
            v = rect.get_width()
            ax.text(v + 0.002, rect.get_y() + rect.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.6, fontweight="bold")
    ax.set_yticks(ya)
    ax.set_yticklabels(ab_labels, fontsize=8.3)
    ax.set_xlim(0.62, max(max(on_ab), max(rc_ab)) + 0.045)
    ax.set_xlabel("Validation ROC-AUC")
    ax.set_title("B. Ablation: signal beyond baseline symptoms", loc="left", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.0, frameon=True, facecolor=PANEL_BG, edgecolor=GRID,
              loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2)

    fig.suptitle(
        "Model Selection & Non-Triviality Audit: Distilled 22-Feature Model Matches Research Ceiling",
        x=0.03, y=0.975, ha="left", fontsize=13.6, fontweight="bold", color=INK,
    )
    _footer(fig, "Validation split strictly isolated (20% stratified by country x outcome). Zero Wave-2 leakage verified by automated pytest guard.")
    fig.tight_layout(rect=[0.01, 0.09, 0.99, 0.93])
    fig.savefig(FIG_DIR / "fig3_ablation_and_benchmark.png", dpi=300)
    plt.close(fig)


def render_fig4_calibration_and_cost(meta: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7))

    # Panel A: Onset reliability diagram
    ax = axes[0]
    for task, color, label in [("onset", RISK, "Onset (cal.)"), ("recovery", TEAL, "Recovery (cal.)")]:
        rb_raw = meta["tasks"][task]["reliability_bins_raw"]
        rb_cal = meta["tasks"][task]["reliability_bins_calibrated"]
        ax.plot([b["mean_pred"] for b in rb_raw], [b["observed_rate"] for b in rb_raw], linestyle=":", marker="^", markersize=4.5, alpha=0.55, color=color, label=f"{task.title()} (raw)")
        ax.plot([b["mean_pred"] for b in rb_cal], [b["observed_rate"] for b in rb_cal], marker="o", markersize=5.5, lw=2.1, color=color, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color=INK, lw=1.0, alpha=0.6, label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed Y2 event rate")
    ax.set_xlim(0, 0.95)
    ax.set_ylim(0, 0.95)
    ax.set_title("A. Reliability diagram (test set)", loc="left", pad=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.3, frameon=True, facecolor=PANEL_BG, edgecolor=GRID, loc="upper left")

    # Panel B: Split-Conformal Coverage vs Target
    ax = axes[1]
    tasks = ["Onset\n(alpha = 0.10)", "Recovery\n(alpha = 0.10)"]
    covs = [meta["tasks"]["onset"]["conformal_test"]["empirical_coverage"] * 100, meta["tasks"]["recovery"]["conformal_test"]["empirical_coverage"] * 100]
    abst = [meta["tasks"]["onset"]["conformal_test"]["abstention_rate"] * 100, meta["tasks"]["recovery"]["conformal_test"]["abstention_rate"] * 100]
    x = np.arange(2)
    b1 = ax.bar(x - 0.18, covs, width=0.34, color=STEEL, label="Empirical test coverage %")
    b2 = ax.bar(x + 0.18, abst, width=0.34, color=OCHRE, label="Abstention (human review) %")
    ax.axhline(90.0, color=RISK, linestyle="--", lw=1.3, label="90% target coverage")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=9.0)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Percentage of held-out test set")
    ax.set_title("B. Split-conformal uncertainty audit", loc="left", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.3, frameon=True, facecolor=PANEL_BG, edgecolor=GRID, loc="upper center", ncol=1)

    # Panel C: Asymmetric cost curve for Onset early warning (C_FN=5, C_FP=1)
    ax = axes[2]
    cc = meta["tasks"]["onset"]["cost_curve_test"]
    ts = [r["threshold"] for r in cc]
    costs = [r["cost_per_1k"] for r in cc]
    opt_t = meta["tasks"]["onset"]["decision_threshold"]
    opt_c = meta["tasks"]["onset"]["test_confusion"]["cost_per_1k_optimal"]
    def_c = meta["tasks"]["onset"]["test_confusion"]["cost_per_1k_default_050"]
    ax.plot(ts, costs, color=RISK, lw=2.3, label="Expected cost / 1,000 adults")
    ax.scatter([opt_t], [opt_c], color=TEAL, s=80, zorder=5, label=f"Optimal τ* = {opt_t:.3f} ({opt_c:.0f})")
    ax.scatter([0.50], [def_c], color=MUTED, s=60, zorder=5, label=f"Default τ = 0.50 ({def_c:.0f})")
    ax.axvline(opt_t, color=TEAL, linestyle="--", lw=1.1, alpha=0.7)
    ax.set_xlabel("Decision threshold (Onset)")
    ax.set_ylabel("Cost units per 1,000 screened (C_FN=5, C_FP=1)")
    ax.set_title("C. Asymmetric prevention cost curve", loc="left", pad=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.3, frameon=True, facecolor=PANEL_BG, edgecolor=GRID, loc="upper left")

    fig.suptitle(
        "Trust Layer Verification: Calibration, Finite-Sample Conformal Coverage & Prevention Economics",
        x=0.03, y=0.98, ha="left", fontsize=13.5, fontweight="bold", color=INK,
    )
    _footer(fig, "All calibrators, conformal quantiles, and thresholds fitted strictly on validation split and evaluated once on untouched held-out test set.")
    fig.tight_layout(rect=[0.01, 0.04, 0.99, 0.93])
    fig.savefig(FIG_DIR / "fig4_calibration_conformal_cost.png", dpi=300)
    plt.close(fig)


def render_fig5_shap_and_loco(meta: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 6.2), gridspec_kw={"width_ratios": [1.05, 1.05, 1.35]})

    # Panel A: Top 12 TreeSHAP — Onset
    ax = axes[0]
    on_sh = meta["tasks"]["onset"]["shap_global_importance"][:12][::-1]
    labels = [FEATURE_LABELS.get(r["feature"], r["feature"]) for r in on_sh]
    vals = [r["mean_abs_shap"] for r in on_sh]
    ax.barh(np.arange(len(labels)), vals, color=RISK, alpha=0.9)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel("Mean |TreeSHAP| (log-odds)")
    ax.set_title("A. Top drivers · Distress Onset", loc="left", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Top 12 TreeSHAP — Recovery
    ax = axes[1]
    rc_sh = meta["tasks"]["recovery"]["shap_global_importance"][:12][::-1]
    labels_r = [FEATURE_LABELS.get(r["feature"], r["feature"]) for r in rc_sh]
    vals_r = [r["mean_abs_shap"] for r in rc_sh]
    ax.barh(np.arange(len(labels_r)), vals_r, color=TEAL, alpha=0.9)
    ax.set_yticks(np.arange(len(labels_r)))
    ax.set_yticklabels(labels_r, fontsize=8.0)
    ax.set_xlabel("Mean |TreeSHAP| (log-odds)")
    ax.set_title("B. Top drivers · Recovery", loc="left", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: 23-Country Leave-One-Country-Out ROC-AUC (Onset)
    ax = axes[2]
    loco_on = sorted(meta["tasks"]["onset"]["loco_23_countries"], key=lambda r: r["roc_auc"])
    loco_rc_map = {r["country_code"]: r["roc_auc"] for r in meta["tasks"]["recovery"]["loco_23_countries"]}
    cnames = [r["country"] for r in loco_on]
    aucs_on = [r["roc_auc"] for r in loco_on]
    aucs_rc = [loco_rc_map.get(r["country_code"], np.nan) for r in loco_on]
    yc = np.arange(len(cnames))
    ax.scatter(aucs_on, yc, color=RISK, s=44, label="Onset LOCO AUC", zorder=4)
    ax.scatter(aucs_rc, yc, color=TEAL, s=44, marker="s", label="Recovery LOCO AUC", zorder=4)
    for i in range(len(cnames)):
        if not np.isnan(aucs_rc[i]):
            ax.plot([aucs_on[i], aucs_rc[i]], [yc[i], yc[i]], color=GRID, lw=1.6, zorder=2)
    ax.set_yticks(yc)
    ax.set_yticklabels(cnames, fontsize=7.8)
    ax.set_xlim(0.49, 0.86)
    ax.axvline(0.50, color=RISK, linestyle=":", lw=1.1, alpha=0.65, label="Random chance (0.50)")
    ax.set_xlabel("Unseen-country ROC-AUC (23-fold LOCO)")
    ax.set_title("C. Cross-cultural transfer (LOCO)", loc="left", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.6, frameon=True, facecolor=PANEL_BG, edgecolor=GRID, loc="lower right")

    fig.suptitle(
        "What Moves a Human Trajectory — and How Well Patterns Transfer Across 23 Unseen Countries",
        x=0.03, y=0.975, ha="left", fontsize=13.5, fontweight="bold", color=INK,
    )
    _footer(fig, "Panels A–B: exact native TreeSHAP on 2,500 held-out test records. Panel C: universal country-free model trained on 22 nations, tested on 23rd.")
    fig.tight_layout(rect=[0.01, 0.04, 0.99, 0.93])
    fig.savefig(FIG_DIR / "fig5_shap_and_loco_23countries.png", dpi=300)
    plt.close(fig)


def main() -> None:
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PANEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))

    render_architecture_diagram()
    render_fig1_youth_paradox(atlas)
    render_fig2_childhood_and_transitions(panel)
    render_fig3_ablation_and_benchmark(meta)
    render_fig4_calibration_and_cost(meta)
    render_fig5_shap_and_loco(meta)
    print(f"[ok] Rendered 6 editorial figures (300 DPI) in {FIG_DIR}")


if __name__ == "__main__":
    main()
