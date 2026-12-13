"""Real OpenML 1597 (ULB Credit Card Fraud) chronological evaluation with bootstrap 95% CIs at 0.1%/0.5%/1% capacity."""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def metrics_at_capacity(y_true: np.ndarray, probs: np.ndarray, capacity: float) -> tuple[float, float]:
    k = max(1, int(round(capacity * len(y_true))))
    top_idx = np.argsort(probs)[::-1][:k]
    tp = float(y_true[top_idx].sum())
    prec = tp / k
    rec = tp / max(float(y_true.sum()), 1.0)
    return prec, rec


def bootstrap_capacity_ci(
    y_true: np.ndarray,
    p_lr: np.ndarray,
    p_hgb: np.ndarray,
    capacity: float,
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    lr_p, lr_r, hgb_p, hgb_r, gains = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.sum() == 0:
            continue
        pl, rl = metrics_at_capacity(yb, p_lr[idx], capacity)
        ph, rh = metrics_at_capacity(yb, p_hgb[idx], capacity)
        lr_p.append(pl)
        lr_r.append(rl)
        hgb_p.append(ph)
        hgb_r.append(rh)
        gains.append((rh - rl) * 100.0)

    p_l, r_l = metrics_at_capacity(y_true, p_lr, capacity)
    p_h, r_h = metrics_at_capacity(y_true, p_hgb, capacity)
    return {
        "capacity_pct": round(capacity * 100.0, 2),
        "logistic": {
            "precision": round(p_l, 4),
            "recall": round(r_l, 4),
            "recall_ci95": [round(float(np.quantile(lr_r, 0.025)), 4), round(float(np.quantile(lr_r, 0.975)), 4)],
        },
        "hgb": {
            "precision": round(p_h, 4),
            "recall": round(r_h, 4),
            "recall_ci95": [round(float(np.quantile(hgb_r, 0.025)), 4), round(float(np.quantile(hgb_r, 0.975)), 4)],
        },
        "recall_gain_pts_hgb_minus_lr": round((r_h - r_l) * 100.0, 2),
        "recall_gain_pts_ci95": [round(float(np.quantile(gains, 0.025)), 2), round(float(np.quantile(gains, 0.975)), 2)],
    }


def load_openml_1597_with_time() -> pd.DataFrame:
    """Read cached OpenML 1597 creditcard.arff.gz directly so 'Time' is preserved (fetch_openml drops it)."""
    arff_gz = Path.home() / "scikit_learn_data/openml/openml.org/data/v1/download/1673544/creditcard.arff.gz"
    cols = []
    data_start = 0
    with gzip.open(arff_gz, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            s = line.strip()
            if s.lower().startswith("@attribute"):
                cols.append(s.split()[1].strip("'\""))
            elif s.lower().startswith("@data"):
                data_start = i + 1
                break
    df = pd.read_csv(arff_gz, skiprows=data_start, header=None, names=cols)
    df["Class"] = df["Class"].astype(str).str.strip("'\"")
    df["is_fraud"] = pd.to_numeric(df["Class"], errors="coerce").astype(int)
    return df


def main() -> None:
    df = load_openml_1597_with_time()
    target_col = "Class"

    # Ensure Time is kept and used for strict chronological ordering
    assert "Time" in df.columns, f"Expected 'Time' column in OpenML 1597, got {list(df.columns)}"
    df = df.sort_values("Time").reset_index(drop=True)
    feat_cols = [c for c in df.columns if c not in {target_col, "is_fraud", "Time"}]

    n = len(df)
    i1, i2 = int(0.6 * n), int(0.8 * n)
    tr, va, te = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]

    X_tr, y_tr = tr[feat_cols].to_numpy(dtype=float), tr["is_fraud"].to_numpy()
    X_va, y_va = va[feat_cols].to_numpy(dtype=float), va["is_fraud"].to_numpy()
    X_te, y_te = te[feat_cols].to_numpy(dtype=float), te["is_fraud"].to_numpy()

    # Fit base models on train, fit isotonic calibration on validation ONLY
    lr_base = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)).fit(X_tr, y_tr)
    hgb_base = HistGradientBoostingClassifier(max_iter=100, max_depth=6, random_state=42).fit(X_tr, y_tr)

    iso_lr = IsotonicRegression(out_of_bounds="clip").fit(lr_base.predict_proba(X_va)[:, 1], y_va)
    iso_hgb = IsotonicRegression(out_of_bounds="clip").fit(hgb_base.predict_proba(X_va)[:, 1], y_va)

    p_lr = iso_lr.predict(lr_base.predict_proba(X_te)[:, 1])
    p_hgb = iso_hgb.predict(hgb_base.predict_proba(X_te)[:, 1])

    cap_results = [bootstrap_capacity_ci(y_te, p_lr, p_hgb, cap, n_boot=500, seed=42) for cap in (0.001, 0.005, 0.01)]
    cap_05 = cap_results[1]
    passed = (cap_05["recall_gain_pts_hgb_minus_lr"] >= 5.0) and (cap_05["recall_gain_pts_ci95"][0] > 0.0)

    report = {
        "dataset": "OpenML 1597 (ULB Credit Card Fraud, DbCL v1.0)",
        "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows_total": n,
        "frauds_total": int(df["is_fraud"].sum()),
        "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
        "test_frauds": int(y_te.sum()),
        "test_summary": {
            "logistic": {"pr_auc": round(float(average_precision_score(y_te, p_lr)), 4), "brier": round(float(brier_score_loss(y_te, p_lr)), 4)},
            "hgb": {"pr_auc": round(float(average_precision_score(y_te, p_hgb)), 4), "brier": round(float(brier_score_loss(y_te, p_hgb)), 4)},
        },
        "capacity_results": cap_results,
        "pass_mark_at_0_5pct_met": passed,
        "selected_model": "hgb" if passed else "logistic",
    }
    out = Path("data/openml_1597_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
