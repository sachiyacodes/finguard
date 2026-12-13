# FinGuard — Chronological Fraud Detection (OpenML 1597)

> **Headline:** *Fixing tied scores and tuning the model changed the picture, but boosting still didn't earn its place.*

Chronological fraud evaluation on **284,807 real card transactions** (`492` frauds) from **OpenML 1597** (ULB Credit Card Fraud, DbCL v1.0, needs no account).

## Key Finding
- **Pre-run pass-conditions commit:** [`b283a8d`](https://github.com/sachiyacodes/finguard/blob/b283a8d/docs/pass-conditions.md) (`+5` recall points at `0.5%` review capacity with 95% bootstrap CI > 0).
- **Split:** Strictly chronological on `Time` (`170,884` train / `56,961` val / `56,962` untouched test with `75` frauds).
- **Result (v2 correction `5921a79`, margin ranking + earliest-`Time` tie-break + val-only regularised HGB):**
  - Overall test PR-AUC (margin): Regularised HGB **`0.7850`** vs Logistic Regression `0.7438` (Platt Brier `0.0004` vs `0.0005`).
  - At **0.5% review capacity**: Logistic Regression caught **85.33% (`64/75`, 95% CI `[77.0%, 92.2%]`)** vs Regularised HGB **84.00% (`63/75`, 95% CI `[75.0%, 91.8%]`)** — gain `-1.33` pts (`[-5.80, +3.08]`).
- **Decision:** Kept **Logistic Regression** because HGB missed the pre-set +5-point gain bar—not because Logistic Regression is clearly better.

Read the full write-up (including the original v1 isotonic-tie run vs v2 correction) in [docs/case-study-finguard.md](docs/case-study-finguard.md).

## Run locally
```powershell
python -m pip install -e ".[dev]"
pytest -q
python scripts/run_openml_1597_v2.py
```

## Limitations
- `V1`–`V28` are anonymised 2013 PCA components; no business reason codes or current-fraud claims are made.
- Margin ranking and HGB tuning were a v2 correction made after seeing the v1 test set.
