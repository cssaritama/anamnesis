"""Codebook-verified recoding and zero-leakage feature engineering for GFS Waves 1 & 2.

Every value range and directionality matches `docs/GFS_codebook_wave2.pdf` verbatim:
- Clinical distress items (DEPRESSED, INTEREST, FEEL_ANXIOUS, CONTROL_WORRY):
  1=Nearly every day, 2=More than half, 3=Several days, 4=Not at all -> recoded 4-x (0..3).
- LONELY: 0=Always, 10=Never -> reversed 10-x so higher = more lonely.
- SUFFERING, BODILY_PAIN, PEACE, LIFE_BALANCE, CAPABLE, FORGIVE, DISCRIMINATED:
  1=Most/Always/A lot, 4=Never/Not at all -> reversed where noted for intuitive direction.
- Sentinel codes (-98, -998, 98, 99, 998, 999, blank strings) are decoded to NaN.
- Only baseline (_Y1) and invariant recruitment fields enter any feature matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COUNTRY_NAMES: dict[int, str] = {
    1: "Argentina",
    2: "Australia",
    3: "Brazil",
    4: "Egypt",
    5: "Germany",
    6: "India",
    7: "Indonesia",
    8: "Israel",
    9: "Japan",
    10: "Kenya",
    11: "Mexico",
    12: "Nigeria",
    13: "Philippines",
    14: "Poland",
    16: "South Africa",
    17: "Spain",
    18: "Tanzania",
    19: "Turkiye",
    20: "United Kingdom",
    22: "United States",
    23: "Sweden",
    24: "Hong Kong",
    25: "China",
}

COUNTRY_ISO3: dict[int, str] = {
    1: "ARG", 2: "AUS", 3: "BRA", 4: "EGY", 5: "DEU", 6: "IND", 7: "IDN", 8: "ISR",
    9: "JPN", 10: "KEN", 11: "MEX", 12: "NGA", 13: "PHL", 14: "POL", 16: "ZAF",
    17: "ESP", 18: "TZA", 19: "TUR", 20: "GBR", 22: "USA", 23: "SWE", 24: "HKG",
    25: "CHN",
}

INCOME_GROUP: dict[int, str] = {
    1: "Upper-Middle", 2: "High", 3: "Upper-Middle", 4: "Lower-Middle",
    5: "High", 6: "Lower-Middle", 7: "Upper-Middle", 8: "High",
    9: "High", 10: "Lower-Middle", 11: "Upper-Middle", 12: "Lower-Middle",
    13: "Lower-Middle", 14: "High", 16: "Upper-Middle", 17: "High",
    18: "Lower-Middle", 19: "Upper-Middle", 20: "High", 22: "High",
    23: "High", 24: "High", 25: "Upper-Middle",
}

GENDER_MAP: dict[int, str] = {1: "Male", 2: "Female", 3: "Other", 4: "Undisclosed"}
EDUCATION_MAP: dict[int, str] = {1: "Primary or less", 2: "Secondary", 3: "University+"}
MARITAL_MAP: dict[int, str] = {
    1: "Single", 2: "Married", 3: "Separated", 4: "Divorced", 5: "Widowed", 6: "Partnered",
}
EMPLOYMENT_MAP: dict[int, str] = {
    1: "Employed", 2: "Self-employed", 3: "Retired", 4: "Student",
    5: "Homemaker", 6: "Unemployed", 7: "Other", 8: "Reserve duty",
}

# Strictly forbidden substrings/names for feature matrices (anti-leakage guard)
FORBIDDEN_FEATURE_TOKENS = (
    "_Y2", "WAVE_Y2", "DOI_ANNUAL_Y2", "FULL_PARTIAL_Y2",
    "ANNUAL_WEIGHT_C2", "ANNUAL_WEIGHT_L2", "ANNUAL_WEIGHT_R2",
    "target", "phq4_y2", "phq2_y2", "gad2_y2", "distressed_y2",
)

# Exact raw columns required from gfs_all_countries_wave2.csv to build the slim panel
RAW_PANEL_COLUMNS: list[str] = [
    "ID", "COUNTRY", "WAVE_Y1", "WAVE_Y2", "MODE_RECRUIT", "MODE_ANNUAL",
    "AGE_Y1", "GENDER", "EDUCATION_3_Y1", "EMPLOYMENT_Y1", "MARITAL_STATUS_Y1",
    "URBAN_RURAL_Y1", "BORN_COUNTRY_Y1", "NUM_CHILDREN_Y1", "NUM_HOUSEHOLD_Y1",
    "OWN_RENT_HOME_Y1", "INCOME_FEELINGS_Y1", "EXPENSES_Y1", "WORRY_SAFETY_Y1",
    "FREEDOM_Y1", "APPROVE_GOVT_Y1", "TRUST_PEOPLE_Y1",
    # Childhood imprint (Y1 retrospective)
    "ABUSED_Y1", "OUTSIDER_Y1", "FATHER_LOVED_Y1", "MOTHER_LOVED_Y1",
    "FATHER_RELATN_Y1", "MOTHER_RELATN_Y1", "PARENTS_12YRS_Y1",
    "HEALTH_GROWUP_Y1", "INCOME_12YRS_Y1", "COVID_DEATH_Y1", "THREAT_LIFE_Y1",
    # Flourishing, meaning, relationships, virtue (Y1)
    "HAPPY_Y1", "LIFE_SAT_Y1", "LIFE_PURPOSE_Y1", "WORTHWHILE_Y1", "HOPE_FUTURE_Y1",
    "EXPECT_GOOD_Y1", "WB_TODAY_Y1", "WB_FIVEYRS_Y1", "MENTAL_HEALTH_Y1", "PHYSICAL_HLTH_Y1",
    "HEALTH_PROB_Y1", "BODILY_PAIN_Y1", "SUFFERING_Y1", "PEACE_Y1", "LIFE_BALANCE_Y1",
    "CAPABLE_Y1", "CONTENT_Y1", "SAT_RELATNSHP_Y1", "BELONGING_Y1", "LONELY_Y1",
    "CLOSE_TO_Y1", "PEOPLE_HELP_Y1", "SHOW_LOVE_Y1", "FORGIVE_Y1", "GRATEFUL_Y1",
    "GIVE_UP_Y1", "PROMOTE_GOOD_Y1", "HELP_STRANGER_Y1", "DONATED_Y1", "VOLUNTEERED_Y1",
    "GROUP_NOT_REL_Y1", "ATTEND_SVCS_Y1", "PRAY_MEDITATE_Y1", "REL_IMPORTANT_Y1",
    "DISCRIMINATED_Y1", "SAT_LIVE_Y1",
    # Embodied habits (Y1)
    "DAYS_EXERCISE_Y1", "CIGARETTES_Y1", "DRINKS_Y1",
    # Big Five TIPI traits (Y1)
    "TRAITS1_Y1", "TRAITS2_Y1", "TRAITS3_Y1", "TRAITS4_Y1", "TRAITS5_Y1",
    "TRAITS6_Y1", "TRAITS7_Y1", "TRAITS8_Y1", "TRAITS9_Y1", "TRAITS10_Y1",
    # Clinical screen items Y1 & Y2 (Y2 strictly for targets + EDA, never features!)
    "DEPRESSED_Y1", "INTEREST_Y1", "FEEL_ANXIOUS_Y1", "CONTROL_WORRY_Y1",
    "DEPRESSED_Y2", "INTEREST_Y2", "FEEL_ANXIOUS_Y2", "CONTROL_WORRY_Y2",
    "LONELY_Y2", "SUFFERING_Y2", "HAPPY_Y2", "LIFE_SAT_Y2", "LIFE_PURPOSE_Y2",
    "MENTAL_HEALTH_Y2", "HOPE_FUTURE_Y2",
    # Survey weights (for weighted population summaries; never features!)
    "ANNUAL_WEIGHT_C1", "ANNUAL_WEIGHT_L2",
]

# Full research model features (strictly baseline Y1 + invariant)
SYMPTOM_ONLY_FEATURES: list[str] = [
    "phq2_y1", "gad2_y1", "phq4_y1", "mental_health_y1",
]

FULL_NUMERIC_FEATURES: list[str] = [
    "age", "education_level", "num_children", "num_household",
    # Baseline distress / health
    "phq2_y1", "gad2_y1", "phq4_y1", "mental_health_y1", "physical_health_y1",
    "suffering_sev_y1", "bodily_pain_sev_y1", "health_prob_y1", "threat_life_sev_y1",
    # Flourishing & meaning
    "happy_y1", "life_sat_y1", "life_purpose_y1", "worthwhile_y1",
    "hope_future_y1", "expect_good_y1", "wb_today_y1", "wb_fiveyrs_y1",
    "optimism_gap_y1", "peace_y1", "life_balance_y1", "capable_y1",
    # Social & relational
    "lonely_rev_y1", "belonging_y1", "content_friends_y1", "sat_relatnshp_y1",
    "close_to_y1", "people_help_y1", "show_love_y1", "discriminated_sev_y1",
    "trust_people_y1", "group_not_rel_y1", "volunteered_y1", "donated_y1",
    "help_stranger_y1", "sat_live_y1",
    # Character & existential
    "forgive_y1", "grateful_y1", "give_up_y1", "promote_good_y1",
    "attend_svcs_y1", "pray_meditate_y1", "rel_important_y1",
    # Material security & agency
    "income_strain_y1", "expenses_secure_y1", "worry_safety_secure_y1",
    "freedom_y1", "approve_govt_y1",
    # Childhood imprint
    "abused_child_y1", "outsider_child_y1", "father_loved_y1", "mother_loved_y1",
    "father_relatn_good_y1", "mother_relatn_good_y1", "health_growup_good_y1",
    "income_12yrs_hardship_y1", "covid_death_y1",
    # Embodied habits
    "days_exercise_y1", "cigarettes_log_y1", "drinks_log_y1",
    # Big Five (TIPI)
    "extraversion_y1", "agreeableness_y1", "conscientiousness_y1",
    "emotional_stability_y1", "openness_y1",
    # Composite domain indices
    "childhood_adversity_idx", "social_capital_idx",
    "existential_anchor_idx", "material_security_idx",
]

FULL_CATEGORICAL_FEATURES: list[str] = [
    "gender", "marital_status", "employment", "urban_rural",
]

# Structural-only ablation (NO PHQ-2/GAD-2/PHQ-4/MENTAL_HEALTH_Y1 symptoms, NO COUNTRY)
STRUCTURAL_ONLY_FEATURES: list[str] = [
    f for f in FULL_NUMERIC_FEATURES
    if f not in {"phq2_y1", "gad2_y1", "phq4_y1", "mental_health_y1", "suffering_sev_y1"}
]

# Distilled 18-feature serving schema (every slider in The Mirror is a real feature!)
SERVING_FEATURES: list[str] = [
    "age",
    "country_code",
    "phq4_y1",
    "mental_health_y1",
    "suffering_sev_y1",
    "bodily_pain_sev_y1",
    "lonely_rev_y1",
    "belonging_y1",
    "close_to_y1",
    "people_help_y1",
    "life_purpose_y1",
    "hope_future_y1",
    "peace_y1",
    "forgive_y1",
    "grateful_y1",
    "expenses_secure_y1",
    "days_exercise_y1",
    "abused_child_y1",
    "outsider_child_y1",
    "emotional_stability_y1",
    "life_balance_y1",
    "discriminated_sev_y1",
]

# Universal serving schema (excludes country_code so unseen countries work cleanly)
SERVING_UNIVERSAL_FEATURES: list[str] = [f for f in SERVING_FEATURES if f != "country_code"]


def clean_num(
    series: pd.Series,
    valid_min: float | None = None,
    valid_max: float | None = None,
    sentinels: tuple[float, ...] = (-98, -998, 98, 99, 998, 999),
) -> pd.Series:
    """Convert GFS object/numeric series to float, decoding blanks and sentinel codes to NaN."""
    cleaned = series.astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
    out = pd.to_numeric(cleaned, errors="coerce")
    out = out.mask(out.isin(sentinels))
    if valid_min is not None:
        out = out.mask(out < valid_min)
    if valid_max is not None:
        out = out.mask(out > valid_max)
    return out.astype("float32")


def _rev_1_4(series: pd.Series) -> pd.Series:
    """Recode 1..4 frequency/severity where 1=highest to 0..3 where 3=highest."""
    return 4.0 - clean_num(series, 1, 4)


def _rev_1_4_to_1_4(series: pd.Series) -> pd.Series:
    """Recode 1..4 where 1=Always/Very good to 1..4 where 4=Always/Very good."""
    return 5.0 - clean_num(series, 1, 4)


def _yes_no_to_binary(series: pd.Series, allow_97: bool = False) -> pd.Series:
    """Recode GFS 1=Yes, 2=No to 1.0/0.0 (excluding 97=DNA if applicable)."""
    sentinels = (-98, -998, 97, 98, 99, 998, 999) if allow_97 else (-98, -998, 98, 99, 998, 999)
    x = clean_num(series, 1, 2, sentinels=sentinels)
    return x.map({1.0: 1.0, 2.0: 0.0}).astype("float32")


def _rev_1_5(series: pd.Series) -> pd.Series:
    """Recode 1..5 where 1=most frequent/best to 1..5 where 5=most frequent/best."""
    return 6.0 - clean_num(series, 1, 5)


def _tipi_trait(pos: pd.Series, neg: pd.Series) -> pd.Series:
    """Compute Ten-Item Personality Inventory (TIPI) trait score on 1..7 (higher = stronger trait).

    Codebook: 1=Agree strongly ... 7=Disagree strongly.
    Reversed item = 8 - raw; non-reversed (negatively worded) = raw.
    """
    pos_r = 8.0 - clean_num(pos, 1, 7)
    neg_r = clean_num(neg, 1, 7)
    return ((pos_r + neg_r) / 2.0).astype("float32")


def build_panel_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw GFS Wave 2 CSV rows into a clean, codebook-verified longitudinal panel."""
    out = pd.DataFrame(index=raw_df.index)

    # Identifiers & survey metadata (never used directly as predictors unless specified)
    out["id"] = raw_df["ID"].astype(str).str.strip()
    out["country_code"] = pd.to_numeric(raw_df["COUNTRY"], errors="coerce").astype("Int16")
    out["country"] = out["country_code"].map(COUNTRY_NAMES).fillna("Unknown")
    out["country_iso3"] = out["country_code"].map(COUNTRY_ISO3).fillna("UNK")
    out["income_group"] = out["country_code"].map(INCOME_GROUP).fillna("Unknown")
    out["completed_y2"] = (raw_df["WAVE_Y2"].astype(str).str.strip() == "2").astype("int8")
    out["mode_recruit"] = clean_num(raw_df["MODE_RECRUIT"], 1, 3)
    out["mode_annual"] = clean_num(raw_df["MODE_ANNUAL"], 1, 3)
    out["annual_weight_c1"] = clean_num(raw_df["ANNUAL_WEIGHT_C1"], 0, 1e6)
    out["annual_weight_l2"] = clean_num(raw_df["ANNUAL_WEIGHT_L2"], 0, 1e6)

    # Demographics (baseline)
    out["age"] = clean_num(raw_df["AGE_Y1"], 18, 99, sentinels=(-998, 998, 999))
    gender_code = clean_num(raw_df["GENDER"], 1, 4)
    out["gender"] = gender_code.map(GENDER_MAP).fillna("Missing")
    out["education_level"] = clean_num(raw_df["EDUCATION_3_Y1"], 1, 3)
    out["marital_status"] = clean_num(raw_df["MARITAL_STATUS_Y1"], 1, 6).map(MARITAL_MAP).fillna("Missing")
    out["employment"] = clean_num(raw_df["EMPLOYMENT_Y1"], 1, 8).map(EMPLOYMENT_MAP).fillna("Missing")
    out["urban_rural"] = clean_num(raw_df["URBAN_RURAL_Y1"], 1, 4).map(
        {1.0: "Rural", 2.0: "Town/Village", 3.0: "Large City", 4.0: "Suburb"}
    ).fillna("Missing")
    out["born_in_country"] = _yes_no_to_binary(raw_df["BORN_COUNTRY_Y1"])
    out["num_children"] = clean_num(raw_df["NUM_CHILDREN_Y1"], 0, 97)
    out["num_household"] = clean_num(raw_df["NUM_HOUSEHOLD_Y1"], 1, 96)

    # Clinical screening scales (Y1 baseline)
    dep_y1 = _rev_1_4(raw_df["DEPRESSED_Y1"])
    int_y1 = _rev_1_4(raw_df["INTEREST_Y1"])
    anx_y1 = _rev_1_4(raw_df["FEEL_ANXIOUS_Y1"])
    wor_y1 = _rev_1_4(raw_df["CONTROL_WORRY_Y1"])
    out["phq2_y1"] = (dep_y1 + int_y1).astype("float32")
    out["gad2_y1"] = (anx_y1 + wor_y1).astype("float32")
    out["phq4_y1"] = (out["phq2_y1"] + out["gad2_y1"]).astype("float32")

    # Baseline well-being, suffering & pain (Y1)
    out["mental_health_y1"] = clean_num(raw_df["MENTAL_HEALTH_Y1"], 0, 10)
    out["physical_health_y1"] = clean_num(raw_df["PHYSICAL_HLTH_Y1"], 0, 10)
    out["health_prob_y1"] = _yes_no_to_binary(raw_df["HEALTH_PROB_Y1"])
    out["suffering_sev_y1"] = _rev_1_4(raw_df["SUFFERING_Y1"])      # 0=Not at all .. 3=A lot
    out["bodily_pain_sev_y1"] = _rev_1_4(raw_df["BODILY_PAIN_Y1"])  # 0=None .. 3=A lot
    out["threat_life_sev_y1"] = _rev_1_4(raw_df["THREAT_LIFE_Y1"])  # 0=Not at all .. 3=A lot

    # Flourishing, meaning & existential anchors (Y1)
    out["happy_y1"] = clean_num(raw_df["HAPPY_Y1"], 0, 10)
    out["life_sat_y1"] = clean_num(raw_df["LIFE_SAT_Y1"], 0, 10)
    out["life_purpose_y1"] = clean_num(raw_df["LIFE_PURPOSE_Y1"], 0, 10)
    out["worthwhile_y1"] = clean_num(raw_df["WORTHWHILE_Y1"], 0, 10)
    out["hope_future_y1"] = clean_num(raw_df["HOPE_FUTURE_Y1"], 0, 10)
    out["expect_good_y1"] = clean_num(raw_df["EXPECT_GOOD_Y1"], 0, 10)
    out["wb_today_y1"] = clean_num(raw_df["WB_TODAY_Y1"], 0, 10)
    out["wb_fiveyrs_y1"] = clean_num(raw_df["WB_FIVEYRS_Y1"], 0, 10)
    out["optimism_gap_y1"] = (out["wb_fiveyrs_y1"] - out["wb_today_y1"]).astype("float32")
    out["peace_y1"] = _rev_1_4_to_1_4(raw_df["PEACE_Y1"])
    out["life_balance_y1"] = _rev_1_4_to_1_4(raw_df["LIFE_BALANCE_Y1"])
    out["capable_y1"] = _rev_1_4_to_1_4(raw_df["CAPABLE_Y1"])

    # Social connection, loneliness & civic context (Y1)
    out["lonely_rev_y1"] = (10.0 - clean_num(raw_df["LONELY_Y1"], 0, 10)).astype("float32")
    out["belonging_y1"] = clean_num(raw_df["BELONGING_Y1"], 0, 10)
    out["content_friends_y1"] = clean_num(raw_df["CONTENT_Y1"], 0, 10)
    out["sat_relatnshp_y1"] = clean_num(raw_df["SAT_RELATNSHP_Y1"], 0, 10)
    out["close_to_y1"] = _yes_no_to_binary(raw_df["CLOSE_TO_Y1"])
    out["people_help_y1"] = clean_num(raw_df["PEOPLE_HELP_Y1"], 0, 10)
    out["show_love_y1"] = clean_num(raw_df["SHOW_LOVE_Y1"], 0, 10)
    out["discriminated_sev_y1"] = _rev_1_4(raw_df["DISCRIMINATED_Y1"])  # 0=Never .. 3=Always
    out["trust_people_y1"] = _rev_1_5(raw_df["TRUST_PEOPLE_Y1"])        # 1=None .. 5=All
    out["group_not_rel_y1"] = _rev_1_5(raw_df["GROUP_NOT_REL_Y1"])      # 1=Never .. 5=>1/wk
    out["volunteered_y1"] = _yes_no_to_binary(raw_df["VOLUNTEERED_Y1"])
    out["donated_y1"] = _yes_no_to_binary(raw_df["DONATED_Y1"])
    out["help_stranger_y1"] = _yes_no_to_binary(raw_df["HELP_STRANGER_Y1"])
    out["sat_live_y1"] = _yes_no_to_binary(raw_df["SAT_LIVE_Y1"])

    # Character, virtue & spirituality (Y1)
    out["forgive_y1"] = _rev_1_4_to_1_4(raw_df["FORGIVE_Y1"])          # 1=Never .. 4=Always
    out["grateful_y1"] = clean_num(raw_df["GRATEFUL_Y1"], 0, 10)
    out["give_up_y1"] = clean_num(raw_df["GIVE_UP_Y1"], 0, 10)
    out["promote_good_y1"] = clean_num(raw_df["PROMOTE_GOOD_Y1"], 0, 10)
    out["attend_svcs_y1"] = _rev_1_5(raw_df["ATTEND_SVCS_Y1"])
    out["pray_meditate_y1"] = _rev_1_4_to_1_4(raw_df["PRAY_MEDITATE_Y1"])
    out["rel_important_y1"] = _yes_no_to_binary(raw_df["REL_IMPORTANT_Y1"])

    # Material security & agency (Y1)
    out["income_strain_y1"] = clean_num(raw_df["INCOME_FEELINGS_Y1"], 1, 4)  # 1=comfort .. 4=very diff
    out["expenses_secure_y1"] = clean_num(raw_df["EXPENSES_Y1"], 0, 10)      # 0=always worry .. 10=never
    out["worry_safety_secure_y1"] = clean_num(raw_df["WORRY_SAFETY_Y1"], 0, 10)
    out["freedom_y1"] = clean_num(raw_df["FREEDOM_Y1"], 0, 10)
    out["approve_govt_y1"] = _rev_1_5(raw_df["APPROVE_GOVT_Y1"])

    # Childhood imprint (Y1 retrospective)
    out["abused_child_y1"] = _yes_no_to_binary(raw_df["ABUSED_Y1"])
    out["outsider_child_y1"] = _yes_no_to_binary(raw_df["OUTSIDER_Y1"], allow_97=True)
    out["father_loved_y1"] = _yes_no_to_binary(raw_df["FATHER_LOVED_Y1"], allow_97=True)
    out["mother_loved_y1"] = _yes_no_to_binary(raw_df["MOTHER_LOVED_Y1"], allow_97=True)
    out["father_relatn_good_y1"] = 5.0 - clean_num(
        raw_df["FATHER_RELATN_Y1"], 1, 4, sentinels=(-98, -998, 97, 98, 99, 998, 999)
    )
    out["mother_relatn_good_y1"] = 5.0 - clean_num(
        raw_df["MOTHER_RELATN_Y1"], 1, 4, sentinels=(-98, -998, 97, 98, 99, 998, 999)
    )
    out["health_growup_good_y1"] = _rev_1_5(raw_df["HEALTH_GROWUP_Y1"])
    out["income_12yrs_hardship_y1"] = clean_num(raw_df["INCOME_12YRS_Y1"], 1, 4)
    out["covid_death_y1"] = _yes_no_to_binary(raw_df["COVID_DEATH_Y1"])

    # Embodied habits (Y1)
    out["days_exercise_y1"] = clean_num(raw_df["DAYS_EXERCISE_Y1"], 0, 7)
    cigs = clean_num(raw_df["CIGARETTES_Y1"], 0, 97)
    drinks = clean_num(raw_df["DRINKS_Y1"], 0, 97)
    out["cigarettes_log_y1"] = np.log1p(cigs).astype("float32")
    out["drinks_log_y1"] = np.log1p(drinks).astype("float32")

    # Big Five TIPI personality scores (1..7)
    out["extraversion_y1"] = _tipi_trait(raw_df["TRAITS1_Y1"], raw_df["TRAITS6_Y1"])
    out["agreeableness_y1"] = _tipi_trait(raw_df["TRAITS7_Y1"], raw_df["TRAITS2_Y1"])
    out["conscientiousness_y1"] = _tipi_trait(raw_df["TRAITS3_Y1"], raw_df["TRAITS8_Y1"])
    out["emotional_stability_y1"] = _tipi_trait(raw_df["TRAITS9_Y1"], raw_df["TRAITS4_Y1"])
    out["openness_y1"] = _tipi_trait(raw_df["TRAITS5_Y1"], raw_df["TRAITS10_Y1"])

    # Engineered domain indices (0..1 normalized composites; NaN-safe row means)
    add_domain_indices(out)

    # Wave 2 outcomes (STRICTLY target / EDA columns — NEVER enter X!)
    dep_y2 = _rev_1_4(raw_df["DEPRESSED_Y2"])
    int_y2 = _rev_1_4(raw_df["INTEREST_Y2"])
    anx_y2 = _rev_1_4(raw_df["FEEL_ANXIOUS_Y2"])
    wor_y2 = _rev_1_4(raw_df["CONTROL_WORRY_Y2"])
    out["phq2_y2"] = (dep_y2 + int_y2).astype("float32")
    out["gad2_y2"] = (anx_y2 + wor_y2).astype("float32")
    out["phq4_y2"] = (out["phq2_y2"] + out["gad2_y2"]).astype("float32")
    out["lonely_rev_y2"] = (10.0 - clean_num(raw_df["LONELY_Y2"], 0, 10)).astype("float32")
    out["suffering_sev_y2"] = _rev_1_4(raw_df["SUFFERING_Y2"])
    out["happy_y2"] = clean_num(raw_df["HAPPY_Y2"], 0, 10)
    out["life_sat_y2"] = clean_num(raw_df["LIFE_SAT_Y2"], 0, 10)
    out["life_purpose_y2"] = clean_num(raw_df["LIFE_PURPOSE_Y2"], 0, 10)
    out["mental_health_y2"] = clean_num(raw_df["MENTAL_HEALTH_Y2"], 0, 10)
    out["hope_future_y2"] = clean_num(raw_df["HOPE_FUTURE_Y2"], 0, 10)

    # Composite distress indicators (PHQ-4 >= 6 standard moderate-to-severe screen)
    out["distressed_y1"] = np.where(out["phq4_y1"].notna(), (out["phq4_y1"] >= 6.0).astype(float), np.nan).astype("float32")
    out["distressed_y2"] = np.where(out["phq4_y2"].notna(), (out["phq4_y2"] >= 6.0).astype(float), np.nan).astype("float32")

    return out


def add_domain_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Compute interpretable 0..1 domain indices in place (shared by train & inference)."""
    adv_parts = pd.DataFrame({
        "abused": df["abused_child_y1"],
        "outsider": df["outsider_child_y1"],
        "no_father_love": 1.0 - df["father_loved_y1"],
        "no_mother_love": 1.0 - df["mother_loved_y1"],
        "hardship": (df["income_12yrs_hardship_y1"] - 1.0) / 3.0,
    })
    df["childhood_adversity_idx"] = adv_parts.mean(axis=1, skipna=True).astype("float32")

    soc_parts = pd.DataFrame({
        "belonging": df["belonging_y1"] / 10.0,
        "people_help": df["people_help_y1"] / 10.0,
        "close_to": df["close_to_y1"],
        "not_lonely": 1.0 - (df["lonely_rev_y1"] / 10.0),
        "content_friends": df["content_friends_y1"] / 10.0,
    })
    df["social_capital_idx"] = soc_parts.mean(axis=1, skipna=True).astype("float32")

    ex_parts = pd.DataFrame({
        "purpose": df["life_purpose_y1"] / 10.0,
        "worthwhile": df["worthwhile_y1"] / 10.0,
        "hope": df["hope_future_y1"] / 10.0,
        "peace": (df["peace_y1"] - 1.0) / 3.0,
        "grateful": df["grateful_y1"] / 10.0,
    })
    df["existential_anchor_idx"] = ex_parts.mean(axis=1, skipna=True).astype("float32")

    mat_parts = pd.DataFrame({
        "expenses": df["expenses_secure_y1"] / 10.0,
        "safety": df["worry_safety_secure_y1"] / 10.0,
        "freedom": df["freedom_y1"] / 10.0,
        "income_ok": 1.0 - ((df["income_strain_y1"] - 1.0) / 3.0),
    })
    df["material_security_idx"] = mat_parts.mean(axis=1, skipna=True).astype("float32")
    return df


def assert_no_leakage(feature_names: list[str]) -> None:
    """Fail loudly if any Wave 2, weight, or target field leaks into model features."""
    lowered = [(name, name.lower()) for name in feature_names]
    offenders = [
        raw
        for raw, low in lowered
        if any(tok.lower() in low for tok in FORBIDDEN_FEATURE_TOKENS)
    ]
    if offenders:
        raise ValueError(f"Data leakage detected in feature list: {offenders}")


def get_transition_cohort(df: pd.DataFrame, task: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return eligible cohort dataframe and binary target for 'onset' or 'recovery'."""
    valid = (
        (df["completed_y2"] == 1)
        & df["distressed_y1"].notna()
        & df["distressed_y2"].notna()
    )
    sub = df.loc[valid].copy()
    if task == "onset":
        cohort = sub.loc[sub["distressed_y1"] == 0.0].copy()
        y = (cohort["distressed_y2"] == 1.0).astype("int8")
        return cohort, y
    if task == "recovery":
        cohort = sub.loc[sub["distressed_y1"] == 1.0].copy()
        y = (cohort["distressed_y2"] == 0.0).astype("int8")
        return cohort, y
    raise ValueError(f"Unknown task '{task}'. Expected 'onset' or 'recovery'.")
