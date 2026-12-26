"""Build the clean, codebook-verified longitudinal Parquet panel from raw GFS Wave 2 CSV."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.download_data import GFS_WAVE2_FILENAME, RAW_DIR, sha256_file
from src.features import RAW_PANEL_COLUMNS, build_panel_dataframe

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
PANEL_PATH = PROCESSED_DIR / "anamnesis_panel.parquet"
COUNTRY_PROFILES_PATH = PROCESSED_DIR / "country_profiles.json"


def build_country_profiles(panel: pd.DataFrame) -> dict:
    """Compute privacy-safe aggregate country profiles for Global Atlas & Mirror presets."""
    valid = panel[
        (panel["completed_y2"] == 1)
        & panel["distressed_y1"].notna()
        & panel["distressed_y2"].notna()
    ].copy()

    def _wmean(s: pd.Series, w: pd.Series) -> float | None:
        m = s.notna() & w.notna() & (w > 0)
        if m.sum() == 0:
            return None
        return round(float((s[m] * w[m]).sum() / w[m].sum()), 3)

    countries = []
    for code, grp in valid.groupby("country_code"):
        code_int = int(code)
        w = grp["annual_weight_l2"]
        y1_nd = grp[grp["distressed_y1"] == 0.0]
        y1_d = grp[grp["distressed_y1"] == 1.0]
        youth = grp[grp["age"].between(18, 29)]
        older = grp[grp["age"] >= 60]

        onset_rate = _wmean(y1_nd["distressed_y2"], y1_nd["annual_weight_l2"]) if len(y1_nd) else None
        recovery_rate = _wmean(1.0 - y1_d["distressed_y2"], y1_d["annual_weight_l2"]) if len(y1_d) else None
        youth_lsat = _wmean(youth["life_sat_y1"], youth["annual_weight_l2"]) if len(youth) else None
        older_lsat = _wmean(older["life_sat_y1"], older["annual_weight_l2"]) if len(older) else None

        # Unweighted medians for safe UI baseline presets
        med_cols = [
            "age", "phq4_y1", "mental_health_y1", "suffering_sev_y1", "bodily_pain_sev_y1",
            "lonely_rev_y1", "belonging_y1", "close_to_y1", "people_help_y1",
            "life_purpose_y1", "hope_future_y1", "peace_y1", "forgive_y1", "grateful_y1",
            "expenses_secure_y1", "days_exercise_y1", "abused_child_y1", "outsider_child_y1",
            "emotional_stability_y1", "life_balance_y1", "discriminated_sev_y1",
        ]
        defaults = {}
        for col in med_cols:
            val = grp[col].median()
            defaults[col] = round(float(val), 2) if pd.notna(val) else 0.0

        countries.append({
            "country_code": code_int,
            "country": str(grp["country"].iloc[0]),
            "iso3": str(grp["country_iso3"].iloc[0]),
            "income_group": str(grp["income_group"].iloc[0]),
            "n_y1": int((panel["country_code"] == code_int).sum()),
            "n_panel": len(grp),
            "distress_y1_rate": _wmean(grp["distressed_y1"], w),
            "distress_y2_rate": _wmean(grp["distressed_y2"], w),
            "onset_rate": onset_rate,
            "recovery_rate": recovery_rate,
            "loneliness_y1_mean": _wmean(grp["lonely_rev_y1"], w),
            "purpose_y1_mean": _wmean(grp["life_purpose_y1"], w),
            "life_sat_y1_mean": _wmean(grp["life_sat_y1"], w),
            "youth_life_sat_y1": youth_lsat,
            "older_life_sat_y1": older_lsat,
            "youth_vs_older_gap": (
                round(youth_lsat - older_lsat, 3)
                if youth_lsat is not None and older_lsat is not None
                else None
            ),
            "abused_child_rate": _wmean(grp["abused_child_y1"], w),
            "preset_defaults": defaults,
        })

    countries.sort(key=lambda r: r["country"])
    return {
        "source": "Global Flourishing Study (Waves 1 & 2, Non-Sensitive, CC BY 4.0)",
        "doi_parent": "https://doi.org/10.17605/OSF.IO/3JTZ8",
        "doi_wave2": "https://doi.org/10.17605/OSF.IO/C8HBK",
        "n_total_y1": len(panel),
        "n_panel_complete": len(valid),
        "countries": countries,
    }


def main() -> None:
    raw_path = RAW_DIR / GFS_WAVE2_FILENAME
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset missing at {raw_path}. Run `python src/download_data.py` first."
        )

    print(f"[load] Reading {raw_path} (sha256={sha256_file(raw_path)[:16]}...) ...")
    raw = pd.read_csv(raw_path, usecols=RAW_PANEL_COLUMNS, low_memory=False)
    panel = build_panel_dataframe(raw)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PANEL_PATH, compression="zstd", index=False)
    size_mb = PANEL_PATH.stat().st_size / 1e6
    print(f"[ok] Saved {PANEL_PATH} ({len(panel):,} rows x {panel.shape[1]} cols, {size_mb:.2f} MB)")

    profiles = build_country_profiles(panel)
    COUNTRY_PROFILES_PATH.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    print(f"[ok] Saved {COUNTRY_PROFILES_PATH} ({len(profiles['countries'])} countries)")


if __name__ == "__main__":
    main()
