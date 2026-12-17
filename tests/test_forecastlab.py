"""Automated checks for the forecasting pipeline. Run with:  pytest -q"""
import numpy as np
import pytest
import torch

from forecastlab import causal, metrics
from forecastlab.backtest import run_backtest, summarize
from forecastlab.baselines import ets, seasonal_naive
from forecastlab.data import TRUE_LIFT, SimConfig, simulate, to_panel
from forecastlab.nn_model import GlobalForecaster, NNConfig, build_dataset, feature_groups

torch.set_num_threads(1)

# Small, fast settings so the whole suite runs in seconds.
SMALL = SimConfig(n_stores=2, n_items=3, n_days=400, seed=1)
FAST_NN = NNConfig(lookback=28, horizon=14, hidden=32, epochs=3)


@pytest.fixture(scope="module")
def df():
    return simulate(SMALL)


@pytest.fixture(scope="module")
def panel(df):
    return to_panel(df)


# --- data -------------------------------------------------------------------
def test_simulation_shape_and_ground_truth(df):
    assert len(df) == 6 * 400                                  # 6 products x 400 days
    assert set(df["true_lift"].unique()) <= set(TRUE_LIFT.values())
    assert 0.05 < df["promo"].mean() < 0.4                     # promos exist, but not every day
    assert (df["sales"] >= 0).all()                            # no negative sales


# --- metrics ----------------------------------------------------------------
def test_metrics_on_hand_calculated_values():
    y = np.array([10.0, 20.0])
    assert metrics.wape(y, y) == 0                             # perfect forecast
    assert metrics.wape(y, np.array([12.0, 18.0])) == pytest.approx(100 * 4 / 30)
    assert metrics.coverage(y, y - 1, y + 1) == 1.0
    assert metrics.pinball(np.array([1.0]), np.array([0.0]), 0.9) == pytest.approx(0.9)


# --- baselines --------------------------------------------------------------
def test_baselines(panel):
    y = panel.Y[0, :200]
    assert np.array_equal(seasonal_naive(y, 14)[:7], y[-7:])   # repeats last week
    f = ets(y, 14)
    assert f.shape == (14,) and (f >= 0).all()


# --- neural network ---------------------------------------------------------
def test_no_leakage_past_cutoff(panel):
    """Every training window's answer must end before the cutoff."""
    X, _, T0 = build_dataset(panel, end=200, cfg=FAST_NN)
    assert (T0 + FAST_NN.horizon <= 200).all()
    assert X.shape[1] == feature_groups(FAST_NN, len(panel.categories))["level"].stop


def test_nn_forecast_shape_and_quantile_order(panel):
    fc = GlobalForecaster(FAST_NN).fit(panel, end=350)
    q = fc.predict(panel, 350)
    assert q.shape == (6, 14, 3)                               # products x days x quantiles
    assert (np.diff(q, axis=-1) >= 0).all()                    # P10 <= P50 <= P90


def test_nn_is_reproducible(panel):
    a = GlobalForecaster(FAST_NN).fit(panel, end=350).predict(panel, 350)
    b = GlobalForecaster(FAST_NN).fit(panel, end=350).predict(panel, 350)
    assert np.allclose(a, b)                                   # same seed -> same answer


# --- backtest ---------------------------------------------------------------
def test_backtest_runs_without_ray(panel):
    scores = run_backtest(panel, n_folds=2, nn_cfg=FAST_NN, use_ray=False)
    assert set(summarize(scores).index) == {"global_nn", "ets", "seasonal_naive"}
    assert len(scores) == 2 * 6 * 3                            # folds x products x models


# --- causal -----------------------------------------------------------------
@pytest.fixture(scope="module")
def causal_df():
    return simulate(SimConfig(n_days=730, seed=3))


def test_naive_lift_is_biased_upward(causal_df):
    truth = causal_df.groupby("category")["true_lift"].first()
    assert (causal.naive_lift(causal_df) > truth + 0.05).all()


def test_adjusted_estimators_recover_true_lift(causal_df):
    truth = causal_df.groupby("category")["true_lift"].first()
    reg = causal.regression_lift(causal_df)["lift"]
    dml = causal.dml_lift(causal_df, n_splits=3)["lift"]
    assert np.abs(reg - truth).max() < 0.06
    assert np.abs(dml - truth).max() < 0.06


# --- explainability ---------------------------------------------------------
def test_explanations_cover_every_group(panel):
    from forecastlab.explain import group_importance

    fc = GlobalForecaster(FAST_NN).fit(panel, end=350)
    imp = group_importance(fc, panel, end=350, n_background=30, n_explain=40)
    assert set(imp.index) == set(feature_groups(FAST_NN, len(panel.categories)))
    assert abs(imp["shap_share"].sum() - 1) < 1e-3
