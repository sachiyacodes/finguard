# FinGuard — Chronological Fraud Detection (OpenML 1597)

FinGuard compares two fraud-detection models on real card transactions, training on earlier ones and testing on later ones. Use it to see whether a more complex model really catches more fraud when a team can only review a small share of transactions.

> **Headline:** *Fixing tied scores and tuning the model changed the picture, but boosting still didn't earn its place.*

The data is **284,807 real card transactions** (`492` frauds) from **OpenML 1597** (ULB Credit Card Fraud, DbCL v1.0, needs no account).

## Quick start
You need Python 3.11 or newer and Git. The demo needs no dataset and takes well under a minute.

**Windows (PowerShell)**
```powershell
git clone https://github.com/sachiyacodes/finguard.git
cd finguard
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python scripts/run_openml_1597_v2.py --demo
```

**Mac and Linux**
```bash
git clone https://github.com/sachiyacodes/finguard.git
cd finguard
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python scripts/run_openml_1597_v2.py --demo
```

The demo runs on **synthetic (generated) transactions**. Its numbers only show that the code works; they are not results.

### Run on the real data
Use the same Python as above:

- `python scripts/run_openml_1597_v2.py` downloads the dataset (a large file) the first time, then reuses it from `scikit_learn_data` in your home folder.
- `python scripts/run_openml_1597_v2.py --data PATH` uses a copy you already have (`.arff`, `.arff.gz` or `.csv`).
- `python -m pytest -q` runs the tests, which need no download.

Reports are written to `data/`, which Git ignores. `scripts/run_openml_1597.py` is the original v1 run, kept for comparison.

## Key Finding
- **Pre-run pass-conditions commit:** [`b283a8d`](https://github.com/sachiyacodes/finguard/blob/b283a8d/docs/pass-conditions.md) (`+5` recall points at `0.5%` review capacity with 95% bootstrap CI > 0).
- **Split:** Strictly chronological on `Time` (`170,884` train / `56,961` val / `56,962` untouched test with `75` frauds).
- **Result (v2 correction `5921a79`, margin ranking + earliest-`Time` tie-break + val-only regularised HGB):**
  - Overall test PR-AUC (margin): Regularised HGB **`0.7850`** vs Logistic Regression `0.7438` (Platt Brier `0.0004` vs `0.0005`).
  - At **0.5% review capacity**: Logistic Regression caught **85.33% (`64/75`, 95% CI `[77.0%, 92.2%]`)** vs Regularised HGB **84.00% (`63/75`, 95% CI `[75.0%, 91.8%]`)** — gain `-1.33` pts (`[-5.80, +3.08]`).
- **Decision:** Kept **Logistic Regression** because HGB missed the pre-set +5-point gain bar—not because Logistic Regression is clearly better.
- **Saved output:** [results/openml_1597_v2.json](results/openml_1597_v2.json) is the report from the published v2 run. Package versions were not recorded, so a rerun with other versions may differ slightly.

Read the full write-up (including the original v1 isotonic-tie run vs v2 correction) in [docs/case-study-finguard.md](docs/case-study-finguard.md).

## Limitations
- `V1`–`V28` are anonymised 2013 PCA components; no business reason codes or current-fraud claims are made.
- Margin ranking and HGB tuning were a v2 correction made after seeing the v1 test set.
- `src/finguard/fraud.py` (cost-based thresholds, anomaly detection, PSI drift score) is tested on generated data only.

## Licence
The code is under the [MIT licence](LICENSE). The dataset is not included and has its own terms (DbCL v1.0).
