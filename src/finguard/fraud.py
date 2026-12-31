"""Seeded ULB-shaped transaction generator, time-ordered splits, and fraud/anomaly models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLS = [f"v{i}" for i in range(1, 9)] + ["log_amount", "hour_of_day"]


def generate_transactions(n: int = 4000, fraud_rate: float = 0.025, seed: int = 42, drift: float = 0.0) -> pd.DataFrame:
    """Generate deterministic time-ordered card transactions with realistic class imbalance."""
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0, 172800, size=n))  # 48 hours in seconds
    y = (rng.random(n) < fraud_rate).astype(int)

    X = rng.normal(drift, 1.0, size=(n, 8))
    # Inject fraud signal on v1..v4
    X[y == 1, 0] -= 2.4
    X[y == 1, 1] += 2.1
    X[y == 1, 2] -= 1.6
    X[y == 1, 3] += 1.3

    amount = np.exp(rng.normal(3.6, 1.1, size=n))
    amount[y == 1] *= rng.uniform(1.2, 2.8, size=int(y.sum()))

    df = pd.DataFrame(X, columns=[f"v{i}" for i in range(1, 9)])
    df["time_sec"] = times
    df["amount"] = np.round(amount, 2)
    df["log_amount"] = np.log1p(df["amount"])
    df["hour_of_day"] = (df["time_sec"] // 3600) % 24
    df["is_fraud"] = y
    return df


def time_ordered_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strictly chronological 60/20/20 split (train / validation / test)."""
    s = df.sort_values("time_sec").reset_index(drop=True)
    n = len(s)
    i1, i2 = int(0.6 * n), int(0.8 * n)
    return s.iloc[:i1].copy(), s.iloc[i1:i2].copy(), s.iloc[i2:].copy()


def optimize_cost_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    review_cost: float = 3.0,
    friction_cost: float = 2.0,
    max_alert_rate: float = 0.05,
) -> dict[str, float]:
    """Choose alert threshold maximizing net savings subject to analyst capacity."""
    thresholds = np.linspace(0.02, 0.98, 97)
    best = {"threshold": 0.5, "net_savings": -1e18, "alert_rate": 0.0, "recall": 0.0, "precision": 0.0}
    total_fraud_amt = float(amounts[y_true == 1].sum())
    n_pos = max(int(y_true.sum()), 1)

    for th in thresholds:
        flagged = probs >= th
        alert_rate = float(flagged.mean())
        if alert_rate > max_alert_rate:
            continue
        tp = flagged & (y_true == 1)
        fp = flagged & (y_true == 0)
        prevented = float(amounts[tp].sum())
        cost = float(flagged.sum()) * review_cost + float(fp.sum()) * friction_cost
        net = prevented - cost
        if net > best["net_savings"]:
            best = {
                "threshold": round(float(th), 3),
                "net_savings": round(net, 2),
                "fraud_prevented": round(prevented, 2),
                "total_fraud_exposure": round(total_fraud_amt, 2),
                "alert_rate": round(alert_rate, 4),
                "recall": round(float(tp.sum() / n_pos), 4),
                "precision": round(float(tp.sum() / max(int(flagged.sum()), 1)), 4),
            }
    return best


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI > 0.25 indicates significant drift)."""
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf  # count values outside the training range in the outer bins
    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    e_pct = np.clip(e_counts / max(len(expected), 1), 1e-4, 1.0)
    a_pct = np.clip(a_counts / max(len(actual), 1), 1e-4, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def run_fraud_pipeline(seed: int = 42) -> dict:
    """Train calibrated LR/RF/HGB + IsolationForest, optimize cost threshold, and check drift."""
    df = generate_transactions(n=3000, seed=seed)
    tr, va, te = time_ordered_split(df)
    X_tr, y_tr = tr[FEATURE_COLS], tr["is_fraud"].to_numpy()
    X_va, y_va = va[FEATURE_COLS], va["is_fraud"].to_numpy()
    X_te, y_te = te[FEATURE_COLS], te["is_fraud"].to_numpy()

    candidates = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed)),
        "random_forest": RandomForestClassifier(n_estimators=80, max_depth=8, class_weight="balanced", random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=80, max_depth=5, random_state=seed),
    }

    results = {}
    best_name, best_pr = None, -1.0
    for name, base_clf in candidates.items():
        cal = CalibratedClassifierCV(base_clf, method="isotonic", cv=3)
        cal.fit(X_tr, y_tr)
        va_prob = cal.predict_proba(X_va)[:, 1]
        te_prob = cal.predict_proba(X_te)[:, 1]
        th_info = optimize_cost_threshold(y_va, va_prob, va["amount"].to_numpy())
        pr = float(average_precision_score(y_te, te_prob))
        results[name] = {
            "test_pr_auc": round(pr, 4),
            "test_roc_auc": round(float(roc_auc_score(y_te, te_prob)), 4),
            "test_brier": round(float(brier_score_loss(y_te, te_prob)), 4),
            "val_threshold": th_info["threshold"],
            "val_net_savings": th_info["net_savings"],
        }
        if pr > best_pr:
            best_name, best_pr = name, pr

    # Unsupervised Isolation Forest comparison
    iso = IsolationForest(contamination=0.025, random_state=seed).fit(X_tr)
    iso_score = -iso.score_samples(X_te)
    results["isolation_forest_unsupervised"] = {
        "test_pr_auc": round(float(average_precision_score(y_te, iso_score)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, iso_score)), 4),
    }

    # Drift check against a shifted period
    shifted = generate_transactions(n=1000, seed=seed + 99, drift=0.6)
    psi_v1_clean = compute_psi(tr["v1"].to_numpy(), te["v1"].to_numpy())
    psi_v1_shifted = compute_psi(tr["v1"].to_numpy(), shifted["v1"].to_numpy())

    return {
        "selected_model": best_name,
        "models": results,
        "drift_psi_v1_test": round(psi_v1_clean, 4),
        "drift_psi_v1_shifted": round(psi_v1_shifted, 4),
        "drift_alert_triggered": psi_v1_shifted > 0.25,
    }
