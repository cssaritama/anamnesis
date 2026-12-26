# ANAMNESIS — Commercial, Impact & Grant Brief

**Status:** Open-source proof asset (`v2.0`, MIT code / CC BY 4.0 data).  
**Live demo:** [https://anamnesis-observatory.onrender.com/](https://anamnesis-observatory.onrender.com/)  
**Infrastructure cost:** **€0 / month** (`759 MB` Docker image, `~129 MiB` live RAM, `0.332 MB` serialized monotonic LightGBM artifacts).

---

## 1. The Opportunity
Preventable psychological distress, burnout, and loneliness cost employers, universities, and health systems billions annually — yet most organizations rely on **reactive snapshots** (wait until someone fails a crisis screen or quits). Meanwhile, emerging "mental-health AI" products frequently lack:
- **Upstream prediction** (12 months before acute onset),
- **Uncertainty abstention** (refusing to guess on noisy recovery cases), and
- **Cross-cultural fairness audits** (measuring where models break outside high-income countries).

ANAMNESIS is an audited, reproducible reference engine built on the **$43.4M Global Flourishing Study** (Harvard × Baylor × Gallup × COS; `207,919` adults across `23` countries) proving how to solve all three cleanly in production.

---

## 2. Three Realistic Monetization & Funding Paths

| Track | Target Buyer / Funder | What They Actually Buy | Indicative Range |
| --- | --- | --- | --- |
| **1. B2B Diagnostic & Retainer** | Mid-to-large employers (CHRO / CPO), universities (student retention) | Deployment of this exact longitudinal *Onset + Recovery* pipeline on the client's own anonymized pulse/HR/student data (not public GFS data) | `€10k–€15k` fixed diagnostic · `€5k–€25k/mo` retainer |
| **2. Vertical B2B API / Audit** | EAP & corporate wellbeing platforms (*BetterUp, Lyra, Spring Health* peers), preventive health insurers | Stateless conformal-abstention scoring API + cross-cultural calibration/fairness audit (`LOCO` protocol) | `€1k–€10k/mo` subscription |
| **3. Non-Dilutive Grants** | John Templeton Foundation, Wellcome Trust, Robert Wood Johnson, EU Horizon / WHO initiatives | Open digital public goods built directly on GFS for youth flourishing, loneliness prevention, and responsible AI | `€50k–€500k+` grant / research partnership |

---

## 3. Honest Risk Register (For Investors & Auditors)
- **Not a consumer subscription app:** Individuals rarely pay for risk scores; revenue comes from B2B retention/prevention budgets, audits, or non-dilutive grants.
- **Not a medical device / diagnosis:** Positioning strictly as population-level triage & organizational decision intelligence avoids SaMD regulatory exposure.
- **False-alarm economics:** Because distress onset is a `12.8%` annual event, screening at high recall (`76.4%`) generates a substantial false-alarm share (`72.3%` at `τ* = 0.1350`, `5,090 / 7,043` flagged) — appropriate only for low-cost, supportive outreach (never punitive or clinical decisions).
- **Noisy recovery uncertainty:** Human recovery depends heavily on unmeasured Year-2 life events, so the split-conformal trust layer abstains on `64.3%` of distressed cases rather than overclaiming.
- **Local recalibration required:** The 23-country LOCO audit proves global models under-predict and lose discrimination in several lower-income nations without local baseline calibration (`0.5337` Nigeria vs. `0.8334` UK).

---

## 4. What Turns This Prototype Into a Funded Venture
1. **Wave 3+ prospective validation** as Harvard/Gallup release future GFS waves.
2. **One pilot partner** (university student-wellbeing office or employer) providing anonymized longitudinal pulse data under a strict privacy DPA.
3. **Formal grant submission** leveraging the open MIT repo, Model Card, and 23-country fairness audit as verifiable prior work.
