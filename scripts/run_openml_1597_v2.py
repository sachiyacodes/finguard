"""FinGuard v2 (post-test-inspection correction): uncalibrated decision_function ranking, earliest-Time tie-break, small val-only HGB tune."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from finguard.openml_data import DataError, load_openml_1597, synthetic_transactions

SYNTHETIC_NOTE = "SYNTHETIC DEMO: generated transactions, not real data. These numbers say nothing about real fraud."


def metrics_at_capacity_tiebreak(y_true: np.ndarray, margins: np.ndarray, times: np.ndarray, capacity: float) -> tuple[float, float]:
    """Rank by descending margin; break ties deterministically by earliest transaction Time."""
    k = max(1, int(round(capacity * len(y_true))))
    order = np.lexsort((times, -margins))[:k]
    tp = float(y_true[order].sum())
    return tp / k, tp / max(float(y_true.sum()), 1.0)


def bootstrap_capacity_ci(
    y_true: np.ndarray,
    m_lr: np.ndarray,
    m_hgb: np.ndarray,
    times: np.ndarray,
    capacity: float,
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    lr_r, hgb_r, gains = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.sum() == 0:
            continue
        _, rl = metrics_at_capacity_tiebreak(yb, m_lr[idx], times[idx], capacity)
        _, rh = metrics_at_capacity_tiebreak(yb, m_hgb[idx], times[idx], capacity)
        lr_r.append(rl)
        hgb_r.append(rh)
        gains.append((rh - rl) * 100.0)

    p_l, r_l = metrics_at_capacity_tiebreak(y_true, m_lr, times, capacity)
    p_h, r_h = metrics_at_capacity_tiebreak(y_true, m_hgb, times, capacity)
    return {
        "capacity_pct": round(capacity * 100.0, 2),
        "logistic": {"precision": round(p_l, 4), "recall": round(r_l, 4), "recall_ci95": [round(float(np.quantile(lr_r, 0.025)), 4), round(float(np.quantile(lr_r, 0.975)), 4)]},
        "hgb": {"precision": round(p_h, 4), "recall": round(r_h, 4), "recall_ci95": [round(float(np.quantile(hgb_r, 0.025)), 4), round(float(np.quantile(hgb_r, 0.975)), 4)]},
        "recall_gain_pts_hgb_minus_lr": round((r_h - r_l) * 100.0, 2),
        "recall_gain_pts_ci95": [round(float(np.quantile(gains, 0.025)), 2), round(float(np.quantile(gains, 0.975)), 2)],
    }


def platt_calibrate(val_margins: np.ndarray, y_val: np.ndarray, test_margins: np.ndarray) -> np.ndarray:
    cal = LogisticRegression(max_iter=500).fit(val_margins.reshape(-1, 1), y_val)
    return cal.predict_proba(test_margins.reshape(-1, 1))[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, metavar="PATH", help="your own copy of the dataset (.arff, .arff.gz or .csv)")
    source.add_argument("--demo", action="store_true", help="run on generated (synthetic) transactions; no download")
    args = parser.parse_args()
    if args.demo:
        print(SYNTHETIC_NOTE)
        df = synthetic_transactions()
    else:
        try:
            df = load_openml_1597(args.data)
        except DataError as exc:
            raise SystemExit(f"\n{exc}") from None
    df = df.sort_values("Time").reset_index(drop=True)
    feat_cols = [c for c in df.columns if c not in {"Class", "is_fraud", "Time"}]

    n = len(df)
    i1, i2 = int(0.6 * n), int(0.8 * n)
    tr, va, te = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]

    X_tr, y_tr = tr[feat_cols].to_numpy(float), tr["is_fraud"].to_numpy()
    X_va, y_va = va[feat_cols].to_numpy(float), va["is_fraud"].to_numpy()
    X_te, y_te, t_te = te[feat_cols].to_numpy(float), te["is_fraud"].to_numpy(), te["Time"].to_numpy(float)

    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)).fit(X_tr, y_tr)

    # Small train/val-only HGB search (4 regularised configs; never touches test)
    grid = [
        {"learning_rate": 0.03, "max_depth": 4, "l2_regularization": 1.0, "min_samples_leaf": 50, "max_iter": 150},
        {"learning_rate": 0.03, "max_depth": 5, "l2_regularization": 5.0, "min_samples_leaf": 50, "max_iter": 150},
        {"learning_rate": 0.05, "max_depth": 4, "l2_regularization": 5.0, "min_samples_leaf": 100, "max_iter": 150},
        {"learning_rate": 0.05, "max_depth": 3, "l2_regularization": 10.0, "min_samples_leaf": 50, "max_iter": 150},
    ]
    best_cfg, best_val_pr, best_hgb = None, -1.0, None
    for cfg in grid:
        clf = HistGradientBoostingClassifier(early_stopping=False, random_state=42, **cfg).fit(X_tr, y_tr)
        val_pr = float(average_precision_score(y_va, clf.decision_function(X_va)))
        if val_pr > best_val_pr:
            best_cfg, best_val_pr, best_hgb = cfg, val_pr, clf

    m_lr_va, m_lr_te = lr.decision_function(X_va), lr.decision_function(X_te)
    m_hgb_va, m_hgb_te = best_hgb.decision_function(X_va), best_hgb.decision_function(X_te)

    p_lr_cal = platt_calibrate(m_lr_va, y_va, m_lr_te)
    p_hgb_cal = platt_calibrate(m_hgb_va, y_va, m_hgb_te)

    cap_results = [bootstrap_capacity_ci(y_te, m_lr_te, m_hgb_te, t_te, cap, n_boot=500, seed=42) for cap in (0.001, 0.005, 0.01)]
    cap_05 = cap_results[1]
    passed = (cap_05["recall_gain_pts_hgb_minus_lr"] >= 5.0) and (cap_05["recall_gain_pts_ci95"][0] > 0.0)

    report = {
        "note": "Correction made AFTER seeing the test set in v1; HGB hyperparameters selected on train/val only.",
        "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "selected_hgb_config_val_only": best_cfg,
        "selected_hgb_val_pr_auc": round(best_val_pr, 4),
        "test_summary": {
            "logistic": {"pr_auc_margin": round(float(average_precision_score(y_te, m_lr_te)), 4), "brier_platt": round(float(brier_score_loss(y_te, p_lr_cal)), 4)},
            "hgb": {"pr_auc_margin": round(float(average_precision_score(y_te, m_hgb_te)), 4), "brier_platt": round(float(brier_score_loss(y_te, p_hgb_cal)), 4)},
        },
        "capacity_results": cap_results,
        "pass_mark_at_0_5pct_met": passed,
        "selected_model": "hgb" if passed else "logistic",
    }
    if args.demo:
        report = {"synthetic": True, **report, "note": SYNTHETIC_NOTE}
    out = Path("data/demo_report_synthetic.json" if args.demo else "data/openml_1597_report_v2.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.demo:
        print(SYNTHETIC_NOTE)


if __name__ == "__main__":
    main()
