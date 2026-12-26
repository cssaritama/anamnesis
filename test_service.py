"""Live HTTP verification client for ANAMNESIS (local, Docker, or cloud URL)."""

from __future__ import annotations

import argparse
import sys

import httpx

SCENARIOS = [
    (
        "Young adult isolated (Onset cohort · USA)",
        {
            "age": 22, "country_code": 22, "phq4_y1": 3, "mental_health_y1": 6,
            "suffering_sev_y1": 1, "lonely_rev_y1": 8, "belonging_y1": 3,
            "close_to_y1": 0, "people_help_y1": 4, "life_purpose_y1": 3,
            "hope_future_y1": 5, "peace_y1": 2, "forgive_y1": 2, "grateful_y1": 5,
            "expenses_secure_y1": 3, "days_exercise_y1": 1,
            "abused_child_y1": 1, "outsider_child_y1": 1,
            "emotional_stability_y1": 3.0, "life_balance_y1": 2, "discriminated_sev_y1": 1,
        },
    ),
    (
        "Resilient anchored adult (Onset cohort · Spain)",
        {
            "age": 48, "country_code": 17, "phq4_y1": 1, "mental_health_y1": 9,
            "suffering_sev_y1": 0, "lonely_rev_y1": 1, "belonging_y1": 9,
            "close_to_y1": 1, "people_help_y1": 9, "life_purpose_y1": 9,
            "hope_future_y1": 9, "peace_y1": 4, "forgive_y1": 4, "grateful_y1": 9,
            "expenses_secure_y1": 8, "days_exercise_y1": 5,
            "abused_child_y1": 0, "outsider_child_y1": 0,
            "emotional_stability_y1": 6.0, "life_balance_y1": 3, "discriminated_sev_y1": 0,
        },
    ),
    (
        "Distressed with strong anchors (Recovery cohort · Japan)",
        {
            "age": 34, "country_code": 9, "phq4_y1": 7, "mental_health_y1": 5,
            "suffering_sev_y1": 2, "lonely_rev_y1": 4, "belonging_y1": 7,
            "close_to_y1": 1, "people_help_y1": 8, "life_purpose_y1": 7,
            "hope_future_y1": 7, "peace_y1": 2, "forgive_y1": 3, "grateful_y1": 7,
            "expenses_secure_y1": 6, "days_exercise_y1": 4,
            "abused_child_y1": 0, "outsider_child_y1": 0,
            "emotional_stability_y1": 4.0, "life_balance_y1": 2, "discriminated_sev_y1": 0,
        },
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:9696")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    with httpx.Client(timeout=30.0) as client:
        h = client.get(f"{base}/health")
        h.raise_for_status()
        print(f"[health] {h.json()}")

        atlas = client.get(f"{base}/atlas")
        atlas.raise_for_status()
        print(f"[atlas]  {len(atlas.json()['countries'])} countries loaded")

        for name, payload in SCENARIOS:
            r = client.post(f"{base}/predict", json=payload)
            r.raise_for_status()
            d = r.json()
            print(
                f"[predict] {name}\n"
                f"          task={d['task']}  cal_prob={d['probability_calibrated']:.4f}  "
                f"tier={d['conformal']['certainty_tier']}  shap_err={d['shap_additivity_error']:.6f}"
            )

        cf = client.post(
            f"{base}/counterfactual",
            json={
                "baseline": SCENARIOS[0][1],
                "lever_deltas": {"belonging_y1": 2, "life_purpose_y1": 2, "days_exercise_y1": 2, "lonely_rev_y1": -2},
            },
        )
        cf.raise_for_status()
        cd = cf.json()
        print(
            f"[counterfactual] {cd['baseline_probability']*100:.1f}% -> "
            f"{cd['counterfactual_probability']*100:.1f}% ({cd['probability_delta_pp']:+.1f} pp)"
        )

    print("[ok] All live checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
