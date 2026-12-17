"""Synthetic multi-series retail demand with a known causal promotion effect.

Why synthetic: the true promotion lift is known, so the causal-inference estimates can be
checked against ground truth. Promotions are deliberately *confounded* with seasonality
(managers promote more in peak season), so a naive promo vs. no-promo comparison is biased.
Swap in real data with `load_long_csv` once the pipeline is validated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CATEGORIES = ("grocery", "household", "electronics")
TRUE_LIFT = {"grocery": 0.15, "household": 0.25, "electronics": 0.40}


@dataclass
class SimConfig:
    n_stores: int = 5
    n_items: int = 6
    start: str = "2023-01-01"
    n_days: int = 900
    dispersion: float = 20.0  # negative-binomial r; higher = less noise
    seed: int = 0


def holidays(dates: pd.DatetimeIndex) -> np.ndarray:
    """Fixed-date holidays plus Black Friday (4th Friday of November)."""
    md = list(zip(dates.month, dates.day, strict=True))
    fixed = np.array([(m, d) in {(1, 1), (7, 1), (12, 24), (12, 25), (12, 26)} for m, d in md])
    black_friday = (dates.month == 11) & (dates.day_of_week == 4) & (dates.day >= 22) & (dates.day <= 28)
    return (fixed | black_friday).astype(np.int8)


def _promo_blocks(p_start: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Promotions run in blocks of 3-7 days; block starts follow a daily probability."""
    promo = np.zeros(len(p_start), dtype=np.int8)
    d = 0
    while d < len(p_start):
        if rng.random() < p_start[d]:
            length = int(rng.integers(3, 8))
            promo[d : d + length] = 1
            d += length + 2  # cool-down between promotions
        else:
            d += 1
    return promo


def simulate(cfg: SimConfig | None = None) -> pd.DataFrame:
    """Return a long DataFrame: one row per series per day.

    Columns: date, series_id, store, item, category, sales, promo, holiday,
    plus ground truth for evaluation only: expected_no_promo, true_lift.
    """
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start, periods=cfg.n_days, freq="D")
    t = np.arange(cfg.n_days)
    dow = dates.day_of_week.values
    doy = dates.day_of_year.values
    hol = holidays(dates)

    frames = []
    for s in range(cfg.n_stores):
        store_scale = rng.lognormal(0.0, 0.3)
        for i in range(cfg.n_items):
            cat = CATEGORIES[i % len(CATEGORIES)]
            base = rng.uniform(20, 80) * store_scale
            trend = rng.normal(3e-4, 3e-4)
            weekly = 1 + rng.uniform(0.1, 0.3) * np.where(dow >= 5, 1.0, -0.4)
            # Seasonal peak around late December.
            yearly = 1 + rng.uniform(0.1, 0.35) * np.cos(2 * np.pi * (doy - 355) / 365.25)
            mu0 = base * np.exp(trend * t) * weekly * yearly * (1 + 0.5 * hol)

            # Confounding: promotions are more likely in high season.
            z = (yearly - yearly.mean()) / (yearly.std() + 1e-9)
            p_start = 1 / (1 + np.exp(-(-3.2 + 1.0 * z)))
            promo = _promo_blocks(p_start, rng)

            lift = TRUE_LIFT[cat]
            mu = mu0 * (1 + lift * promo)
            r = cfg.dispersion
            sales = rng.negative_binomial(r, r / (r + mu))

            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "series_id": f"s{s}_i{i}",
                        "store": f"store_{s}",
                        "item": f"item_{i}",
                        "category": cat,
                        "sales": sales.astype(float),
                        "promo": promo,
                        "holiday": hol,
                        "expected_no_promo": mu0,
                        "true_lift": lift,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def load_long_csv(path: str, date_col="date", id_col="series_id", target_col="sales") -> pd.DataFrame:
    """Load real data in long format. Needs date, series_id, sales; promo/holiday/category optional."""
    df = pd.read_csv(path, parse_dates=[date_col]).rename(
        columns={date_col: "date", id_col: "series_id", target_col: "sales"}
    )
    for col, default in (("promo", 0), ("holiday", 0), ("category", "all")):
        if col not in df:
            df[col] = default
    return df.sort_values(["series_id", "date"]).reset_index(drop=True)


@dataclass
class Panel:
    """Dense arrays for modelling. Y, P: [series, time]; holiday, dow: [time]."""

    series_ids: list[str]
    dates: pd.DatetimeIndex
    Y: np.ndarray
    P: np.ndarray
    holiday: np.ndarray
    dow: np.ndarray
    category_idx: np.ndarray
    categories: list[str]


def to_panel(df: pd.DataFrame) -> Panel:
    wide = df.pivot(index="series_id", columns="date", values="sales").sort_index()
    promo = df.pivot(index="series_id", columns="date", values="promo").loc[wide.index]
    hol = df.drop_duplicates("date").set_index("date")["holiday"].loc[wide.columns]
    cats = df.drop_duplicates("series_id").set_index("series_id")["category"].loc[wide.index]
    cat_list = sorted(cats.unique())
    return Panel(
        series_ids=list(wide.index),
        dates=pd.DatetimeIndex(wide.columns),
        Y=wide.to_numpy(dtype=float),
        P=promo.to_numpy(dtype=float),
        holiday=hol.to_numpy(dtype=float),
        dow=pd.DatetimeIndex(wide.columns).day_of_week.to_numpy(),
        category_idx=cats.map({c: k for k, c in enumerate(cat_list)}).to_numpy(),
        categories=cat_list,
    )
