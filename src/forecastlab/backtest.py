"""Rolling-origin backtesting. Per-product baselines can run in parallel with Ray."""
import numpy as np
import pandas as pd

from . import metrics
from .baselines import forecast_chunk
from .nn_model import GlobalForecaster, NNConfig


def make_cutoffs(T, h, n_folds):
    return [T - h * (n_folds - k) for k in range(n_folds)]


def _chunk_task(Y, idx, cutoff, h):
    """One unit of work: run the baselines for the products in idx."""
    return forecast_chunk(Y[idx], cutoff, h)


def run_baselines(Y, cutoff, h, use_ray=False, n_chunks=4):
    """Split the products into n_chunks groups and forecast each group, in parallel if use_ray."""
    chunks = np.array_split(np.arange(Y.shape[0]), n_chunks)
    if use_ray:
        import ray
        remote_task = ray.remote(_chunk_task)          # turn the function into a Ray task
        Y_ref = ray.put(Y)                              # put the data in shared memory ONCE
        futures = [remote_task.remote(Y_ref, idx, cutoff, h) for idx in chunks]   # start all
        results = ray.get(futures)                      # wait for all to finish
    else:
        results = [_chunk_task(Y, idx, cutoff, h) for idx in chunks]
    # Stitch the chunks back together, in the original product order.
    return {name: np.concatenate([r[name] for r in results]) for name in results[0]}


def run_backtest(panel, n_folds=3, nn_cfg=None, use_ray=False, n_chunks=4):
    nn_cfg = nn_cfg or NNConfig()
    h = nn_cfg.horizon
    T = panel.Y.shape[1]
    if use_ray:
        import ray
        ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)

    rows = []
    for fold, cutoff in enumerate(make_cutoffs(T, h, n_folds)):
        base = run_baselines(panel.Y, cutoff, h, use_ray, n_chunks)
        nn_q = GlobalForecaster(nn_cfg).fit(panel, end=cutoff).predict(panel, cutoff)
        for s, sid in enumerate(panel.series_ids):
            history = panel.Y[s, :cutoff]
            actual = panel.Y[s, cutoff:cutoff + h]
            forecasts = {name: preds[s] for name, preds in base.items()}
            forecasts["global_nn"] = nn_q[s, :, 1]
            for name, forecast in forecasts.items():
                row = {
                    "fold": fold,
                    "series_id": sid,
                    "model": name,
                    "mase": metrics.mase(actual, forecast, history),
                    "smape": metrics.smape(actual, forecast),
                    "wape": metrics.wape(actual, forecast),
                }
                if name == "global_nn":
                    row["coverage_80"] = metrics.coverage(actual, nn_q[s, :, 0], nn_q[s, :, 2])
                rows.append(row)
    return pd.DataFrame(rows)


def summarize(scores):
    cols = ["mase", "smape", "wape", "coverage_80"]
    return scores.groupby("model")[cols].mean().sort_values("mase").round(3)
