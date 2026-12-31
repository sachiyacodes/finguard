"""Tests for FinGuard time splits, cost threshold optimizer, PSI drift, and full pipeline."""

import numpy as np

from finguard.fraud import (
    compute_psi,
    generate_transactions,
    optimize_cost_threshold,
    run_fraud_pipeline,
    time_ordered_split,
)


def test_time_ordered_split_has_no_leakage():
    df = generate_transactions(n=500, seed=7)
    tr, va, te = time_ordered_split(df)
    assert tr["time_sec"].max() <= va["time_sec"].min()
    assert va["time_sec"].max() <= te["time_sec"].min()


def test_psi_detects_shift():
    rng = np.random.default_rng(42)
    base = rng.normal(0, 1, 1000)
    same = rng.normal(0, 1, 1000)
    shifted = rng.normal(1.2, 1, 1000)
    assert compute_psi(base, same) < 0.1
    assert compute_psi(base, shifted) > 0.25


def test_cost_threshold_and_pipeline():
    res = run_fraud_pipeline(seed=42)
    assert res["selected_model"] in res["models"]
    assert res["models"][res["selected_model"]]["test_pr_auc"] > 0.5
    assert res["drift_alert_triggered"] is True

    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.05, 0.10, 0.20, 0.85, 0.90])
    amt = np.array([50.0, 50.0, 50.0, 500.0, 400.0])
    th = optimize_cost_threshold(y, p, amt, max_alert_rate=0.5)
    assert th["net_savings"] > 0


def test_psi_counts_values_outside_the_training_range():
    base = np.linspace(0, 1, 1000)
    # Move every second value far outside the training range. Nine 10% bins halve and one outer bin gets the rest.
    expected = 9 * (0.05 - 0.10) * np.log(0.05 / 0.10) + (0.55 - 0.10) * np.log(0.55 / 0.10)  # about 1.08
    for far_away in (50.0, -50.0):
        actual = base.copy()
        actual[::2] = far_away
        assert np.isclose(compute_psi(base, actual), expected, rtol=0.02)
