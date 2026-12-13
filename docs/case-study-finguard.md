# FinGuard — Chronological Fraud Detection Case Study (OpenML 1597)

> **Status: Complete & verified on real OpenML 1597 (`284,807` transactions, `492` frauds).**  
> **Pre-run pass-conditions commit:** `b283a8d` (`docs/pass-conditions.md`).

## 1. Question & Protocol
- **Question:** On real `Time`-ordered card transactions, does `HistGradientBoostingClassifier` gain at least +5 recall points (with 95% bootstrap CI > 0) over Logistic Regression at 0.5% review capacity?
- **Data:** OpenML 1597 (ULB Credit Card Fraud, DbCL v1.0). Loaded directly from `creditcard.arff.gz` so `Time` is preserved (`fetch_openml` drops `Time` by default).
- **Split:** Strictly chronological `60%` train (`170,884`) / `20%` validation (`56,961`) / `20%` untouched test (`56,962`, `75` frauds).
- **Calibration:** Isotonic regression fitted on validation data only.

## 2. Untouched Test Results (500-Draw Bootstrap 95% CIs)

| Review Capacity | Logistic Regression (Prec / Recall [95% CI]) | HistGradientBoosting (Prec / Recall [95% CI]) | Gain (HGB − LR, pts [95% CI]) |
|---:|---|---|---|
| **0.1%** | `89.47%` / `68.00%` `[58.2%, 76.1%]` | `42.11%` / `32.00%` `[31.6%, 51.3%]` | `-36.00` `[-36.57, -14.38]` |
| **0.5%** | **`22.11%` / `84.00%` `[76.7%, 91.9%]`** | `16.49%` / `62.67%` `[50.3%, 72.8%]` | **`-21.33` `[-32.39, -13.17]`** |
| **1.0%** | `11.40%` / `86.67%` `[78.6%, 93.3%]` | `8.25%` / `62.67%` `[50.7%, 73.1%]` | `-24.00` `[-33.33, -14.38]` |

- **Overall test PR-AUC / Brier:** Logistic Regression **`0.7505` / `0.0005`** vs HistGradientBoosting `0.3349` / `0.0009`.
- **Pass Mark (+5 recall pts at 0.5% capacity, 95% CI > 0):** **FAIL (`pass_mark_met: false`).**
- **Decision:** **Keep Logistic Regression** (which catches **84.0% of fraud** while reviewing only **0.5%** of transactions) and drop the gradient-boosting complexity claim.

## 3. Limitations
- Features `V1`–`V28` are anonymised PCA components; no business reason codes are claimed from them.
- The dataset spans two days of European card transactions from 2013; no claim is made about current fraud patterns.
