# FinGuard — Chronological Fraud Detection Case Study (OpenML 1597)

> **Status: Complete & verified on real OpenML 1597 (`284,807` transactions, `492` frauds).**  
> **Note on provenance:** FinGuard replaced CommerceLab as the third core project because OpenML 1597 runs offline with no BigQuery account and adds Finance/Fraud diversity alongside Retail (RetailPulse) and E-Commerce Data Engineering (DataFlow).  
> **Post-test correction:** The v1 run (`a945238`) ranked on isotonic-calibrated probabilities, which collapsed HGB to `7` unique scores (`741` ties at `0.5%` and `1.0%`) and LR to `22` unique scores (`176` ties at `0.5%`). The v2 run below (`5921a79`) is a **correction made after seeing the test set**: it ranks on uncalibrated `decision_function` margins with earliest-`Time`-first tie-breaking everywhere, fits Platt/sigmoid calibration on validation for Brier score, and tunes a 4-config regularised HGB grid on train/validation only.

## 1. Untouched Test Results (v2 — Margin Ranking, 500-Draw Bootstrap 95% CIs)

- **Split:** Strictly chronological on `Time` (`170,884` train / `56,961` val / `56,962` test with `75` frauds).
- **Test PR-AUC (margin) / Platt Brier:** Logistic Regression `0.7438` / `0.0005` vs Regularised HGB **`0.7850` / `0.0004`**.

| Review Capacity | Logistic Regression (Prec / Recall [95% CI]) | Regularised HGB (Prec / Recall [95% CI]) | Gain (HGB − LR, pts [95% CI]) |
|---:|---|---|---|
| **0.1%** | `89.47%` / `68.00%` `[57.3%, 76.8%]` | `89.47%` / `68.00%` `[59.3%, 78.8%]` | `0.00` `[-3.87, +8.39]` |
| **0.5%** | **`22.46%` / `85.33%` `[77.0%, 92.2%]`** | `22.11%` / `84.00%` `[75.0%, 91.8%]` | **`-1.33` `[-5.80, +3.08]`** |
| **1.0%** | `11.40%` / `86.67%` `[78.5%, 93.6%]` | `11.58%` / `88.00%` `[80.2%, 94.6%]` | `+1.33` `[0.00, +4.33]` |

- **Pass Mark (+5 recall pts at 0.5% capacity, 95% CI > 0):** **FAIL (`pass_mark_met: false`).**
- **Decision:** **Keep Logistic Regression** (85.33% recall at 0.5% capacity). Even after fixing the isotonic tie bug and fairly regularising HGB (which improved HGB's PR-AUC to `0.7850`), HGB does not beat Logistic Regression at the target 0.5% review budget.

## 2. Limitations
- `V1`–`V28` are anonymised PCA components; no business reason codes are claimed.
- Data is two days of 2013 European card transactions; no claim is made about current fraud patterns.
