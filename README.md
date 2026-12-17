# Demand Forecasting Lab

[![ci](https://github.com/ek-neize/demand-forecasting-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ek-neize/demand-forecasting-lab/actions/workflows/ci.yml)

Global deep-learning demand forecasting with rolling-origin backtesting, Ray parallelism,
causal promotion-lift estimation and SHAP explainability.

It answers two business questions:
1. **How much will we sell over the next 4 weeks, and how uncertain is that?**
2. **Do promotions work, and by how much?** Promotions cluster in peak season, so a naive
   comparison overstates their effect.

> Data: a simulated retail panel (30 products × 900 days) with a **known** promotion effect,
> so every method can be checked against ground truth. Real-data loading is on the roadmap.

## Results

**Forecast accuracy** (3 rolling folds × 28-day horizon; lower is better)

| model | MASE | WAPE | 80% interval coverage |
|---|---|---|---|
| Global NN (PyTorch, quantile) | 0.635 | 22.6% | 79% |
| ETS (damped Holt-Winters) | 0.643 | 23.0% | – |
| Seasonal naive | 0.896 | 32.2% | – |

Overall accuracy is roughly tied with ETS (ETS won 1 of 3 folds). The NN's advantage is on
**promotion days**: it uses the planned promo calendar, so its WAPE stays at 22.9% while
ETS rises to 24.7% (135 promo days, so indicative).

**Promotion lift** (true vs. estimated)

| category | true | naive | regression | double ML |
|---|---|---|---|---|
| electronics | 40% | 55% | 36% | 41% |
| grocery | 15% | 36% | 18% | 18% |
| household | 25% | 50% | 25% | 26% |

Across 4 random datasets, naive overstated lift every time (by 9–25 points) and DML stayed
within ~4 points. Its 95% intervals covered the truth 10 of 12 times, so they're slightly
overconfident.

**Explainability** (SHAP, confirmed by permutation importance): recent sales 49%, past
promotions 30%, planned promotions 16%, holidays 3%. The model learned to discount
promo-inflated history when estimating the baseline.

**Performance:** parallelising per-product model fitting with Ray cut the full backtest from
27.2s to 12.1s on 8 cores (2.2×, identical results). NN training is now ~80% of the runtime,
so the next step is parallelising training per fold.

## Project layout

```
src/forecastlab/
  data.py       simulator with a known, confounded promo effect
  metrics.py    MASE, sMAPE, WAPE, interval coverage, pinball loss
  baselines.py  seasonal naive, damped Holt-Winters (statsmodels)
  nn_model.py   global multi-horizon quantile MLP (PyTorch), early stopping
  backtest.py   rolling-origin evaluation, optional Ray parallelism
  causal.py     naive vs. fixed-effects regression vs. double machine learning
  explain.py    SHAP + permutation importance by input group
tests/          pytest suite (leakage, reproducibility, known-truth recovery)
notebooks/      step-by-step exploration
```

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,ray]"
pytest -q
```
