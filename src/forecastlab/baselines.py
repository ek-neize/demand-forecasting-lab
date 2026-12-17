"""Statistical baselines, fitted per series."""
import warnings

import numpy as np


def seasonal_naive(history, h, m=7):
    last = history[-m:]                                   # the last 7 days
    return np.tile(last, int(np.ceil(h / m)))[:h]         # repeat them to fill h days


def ets(history, h, m=7):
    """Damped-trend additive Holt-Winters on log1p(sales)."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            np.log1p(history), trend="add", damped_trend=True,
            seasonal="add", seasonal_periods=m,
        ).fit()
    return np.clip(np.expm1(fit.forecast(h)), 0, None)   # back to units; no negative sales

BASELINES = {"seasonal_naive": seasonal_naive, "ets": ets}


def forecast_chunk(Y_chunk, cutoff, h):
    """Run every baseline on a group of products. Returns {model: array [n_products, h]}."""
    return {
        name: np.stack([fn(y[:cutoff], h) for y in Y_chunk])
        for name, fn in BASELINES.items()
    }
