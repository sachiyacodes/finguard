# FinGuard — Chronological Fraud Detection Case Study (OpenML 1597)

> **Headline:** *Fixing tied scores and tuning the model changed the picture, but boosting still didn't earn its place.*  
> **Status: Complete & verified on real OpenML 1597 (`284,807` transactions, `492` frauds).**  
> **Pre-run pass-conditions commit:** `b283a8d` (`docs/pass-conditions.md`).  
> **Note on provenance:** FinGuard replaced CommerceLab as the third core project because OpenML 1597 needs no account and adds Finance/Fraud diversity alongside Retail (RetailPulse) and E-Commerce Data Engineering (DataFlow).  
> **Post-test correction:** Two separate fixes were made after seeing the v1 test set (`a945238`): (1) **uncalibrated `decision_function` margin ranking** (with earliest-`Time`-first tie-breaking everywhere) fixed the isotonic score-tie plateaus (`741` HGB ties / `176` LR ties at `0.5%`), and (2) **regularised train/val-only HGB tuning** raised HGB's PR-AUC (its raw v1 PR-AUC was already only `0.3354`). Platt/sigmoid calibration on validation is kept for probabilities and Brier score.

## 1. Untouched Test Results (v2 — Margin Ranking, 500-Draw Bootstrap 95% CIs)

- **Split:** Strictly chronological on `Time` (`170,884` train / `56,961` val / `56,962` test with `75` frauds).
- **Test PR-AUC (margin) / Platt Brier:** Logistic Regression `0.7438` / `0.0005` vs Regularised HGB **`0.7850` / `0.0004`**.

| Review Capacity | Logistic Regression (Prec / Recall [95% CI]) | Regularised HGB (Prec / Recall [95% CI]) | Gain (HGB − LR, pts [95% CI]) |
|---:|---|---|---|
| **0.1%** | `89.47%` / `68.00%` `[57.3%, 76.8%]` | `89.47%` / `68.00%` `[59.3%, 78.8%]` | `0.00` `[-3.87, +8.39]` |
| **0.5%** | **`22.46%` / `85.33%` `[77.0%, 92.2%]`** | `22.11%` / `84.00%` `[75.0%, 91.8%]` | **`-1.33` `[-5.80, +3.08]`** |
| **1.0%** | `11.40%` / `86.67%` `[78.5%, 93.6%]` | `11.58%` / `88.00%` `[80.2%, 94.6%]` | `+1.33` `[0.00, +4.33]` |

- **Pass Mark (+5 recall pts at 0.5% capacity, 95% CI > 0):** **FAIL (`pass_mark_met: false`).**
- **Decision:** Regularised HGB achieved the higher overall PR-AUC (`0.7850` vs `0.7438`), but at 0.5% review capacity the two models differed by **one fraud (`64` vs `63` of `75`)**. We **kept Logistic Regression** because HGB missed the pre-set +5-point gain bar—not because Logistic Regression is clearly better.

### Original v1 Run vs v2 Correction (0.5% Capacity)
- **Original v1 (`a945238`, isotonic-calibrated ranking, `741` HGB ties / `176` LR ties):** LR `84.00%` (`0.7505` PR-AUC) vs HGB `62.67%` (`0.3349` PR-AUC), gain `-21.33` pts.
- **Corrected v2 (`5921a79`, uncalibrated margin ranking, earliest-`Time` tie-break, val-only HGB tune):** LR `85.33%` (`64/75`, `0.7438` PR-AUC) vs HGB `84.00%` (`63/75`, `0.7850` PR-AUC), gain `-1.33` pts (`[-5.80, +3.08]`).

## 2. Limitations
- `V1`–`V28` are anonymised PCA components; no business reason codes are claimed.
- Data is two days of 2013 European card transactions; no claim is made about current fraud patterns.
