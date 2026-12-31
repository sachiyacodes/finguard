# Executive Decision Memo — FinGuard

**To:** Head of Fraud Operations & Credit Risk  
**From:** Data Science & Business Analytics  
**Subject:** Cost-sensitive alert thresholding under analyst capacity constraints

## 1. Business Problem
Optimizing fraud models for raw accuracy or default `0.50` probability thresholds wastes analyst capacity on low-value false alarms while missing high-value fraud.

## 2. Recommendation
1. Evaluate all models on **strictly chronological splits** using **PR-AUC** and **isotonic-calibrated probabilities**.
   > **Note (added later):** the v2 evaluation dropped isotonic calibration, because it gave many transactions the same score and so could not rank them. v2 ranks by the raw model margin and uses Platt (sigmoid) calibration for probabilities. See the [case study](case-study-finguard.md).
2. Set the production alert threshold by **maximizing net savings** ($\text{Fraud Prevented} - \text{Review Cost} - \text{Customer Friction}$) subject to the team's daily alert-rate budget ($\le 5\%$).
3. Monitor feature distributions continuously with **Population Stability Index (PSI)** and trigger retraining whenever $\text{PSI} > 0.25$.

## 3. Risks & Governance
- PCA-anonymized transaction features limit direct human interpretability; pair model scores with transaction-level context (merchant, velocity, device) in production.
- Threshold assumptions (€3 review cost, €2 friction) must be recalibrated quarterly with Finance.
