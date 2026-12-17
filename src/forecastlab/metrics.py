"""Forecast accuracy metrics."""

import numpy as np


def mase(y, yhat, insample, m=7):
    """Mean absolute scaled error vs. the in-sample seasonal-naive error."""
    scale = np.mean(np.abs(insample[m:] - insample[:-m])) # error of "copy last week" on history.
    return float(np.mean(np.abs(y - yhat)) / max(scale, 1e-9))

def smape(y, yhat):
    denom =np.abs(y) + np.abs(yhat)
    ratio = np.where(denom == 0, 0.0, 2 * np.abs(y - yhat) / np.where(denom == 0, 1, denom))
    return float(100 * np.mean(ratio))

def wape(y, yhat):
    return float(100 * np.sum(np.abs(y - yhat)) / max(np.sum(np.abs(y)), 1e-9))


def coverage(y, lo, hi):
    """Share of actuals that fall inside the [lo, hi] interval."""
    return float(np.mean((y >= lo) & (y <= hi)))


def pinball(y, q_pred, q):
    """Quantile loss for one quantile q."""
    diff = y - q_pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))
