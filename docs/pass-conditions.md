# FinGuard — Pre-Committed Pass Conditions (v2)

**Question:** On real time-ordered card transactions, does a gradient-boosted classifier catch meaningfully more fraud at 0.5% review capacity than logistic regression?

**Data:** OpenML 1597 (ULB Credit Card Fraud, DbCL v1.0): two days of anonymised card transactions (`284,807` rows, `492` fraud cases).

## Pre-Committed Rules & Pass Mark
1. **Chronological split:** Keep `Time` and split strictly chronologically (`60%` train / `20%` validation / `20%` test).
2. **Validation-only calibration & thresholds:** Fit isotonic calibration on validation data only; never tune on test.
3. **Capacity metrics:** Report precision and recall at **0.1%, 0.5%, and 1.0% review capacity** on the untouched test set, with bootstrap 95% intervals.
4. **Pass mark:** At **0.5% review capacity**, `HistGradientBoostingClassifier` gains **at least +5.0 recall points** over Logistic Regression, with the **bootstrap 95% CI of the gain strictly above zero**. Otherwise fall back to Logistic Regression.
5. **Honest limitations:** No business reason codes from anonymised PCA components (`V1`–`V28`), and no claim about current fraud patterns.
