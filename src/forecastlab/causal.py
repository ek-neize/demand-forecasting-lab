"""Causal estimates of promotion lift, from worst to best:
1. naive        - promo vs non-promo average. Biased by seasonal confounding.
2. regression   - log-linear OLS with fixed effects and calendar controls.
3. double ML    - flexible ML nuisance models + cross-fitting (Chernozhukov et al., 2018).
Lift is reported as a multiplicative effect: exp(coefficient) - 1.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold


def naive_lift(df):
    avg = df.groupby(["category", "promo"])["sales"].mean().unstack()
    return avg[1] / avg[0] - 1


def _lift_row(cat, coef, se):
    """Log-scale coefficient and standard error -> % lift with a 95% confidence interval."""
    return {
        "category": cat,
        "lift": np.expm1(coef),
        "lo95": np.expm1(coef - 1.96 * se),
        "hi95": np.expm1(coef + 1.96 * se),
    }


def _fourier(d, k_max=3):
    """Smooth yearly seasonality as sine/cosine waves of day-of-year."""
    doy = d["date"].dt.day_of_year
    names = []
    for k in range(1, k_max + 1):
        d[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        d[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
        names += [f"sin{k}", f"cos{k}"]
    return names


def regression_lift(df):
    import statsmodels.formula.api as smf

    d = df.copy()
    d["y"] = np.log1p(d["sales"])
    d["dow"] = d["date"].dt.day_of_week
    d["t"] = (d["date"] - d["date"].min()).dt.days / 365.25
    seasonal = _fourier(d)
    formula = (
        "y ~ promo:C(category)"            # the effect we want, one per category
        " + C(series_id)"                  # each product's own base level
        " + C(series_id):t"                # each product's own trend
        " + C(dow) + holiday + " + " + ".join(seasonal)   # calendar controls
    )
    fit = smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["series_id"]})
    rows = []
    for cat in sorted(d["category"].unique()):
        name = f"promo:C(category)[{cat}]"
        rows.append(_lift_row(cat, fit.params[name], fit.bse[name]))
    return pd.DataFrame(rows).set_index("category")


def _controls(df):
    """Everything that might drive BOTH promotions and sales (the confounders)."""
    X = pd.DataFrame(index=df.index)
    d = df.copy()
    for name in _fourier(d):
        X[name] = d[name]
    X["dow"] = df["date"].dt.day_of_week
    X["holiday"] = df["holiday"]
    X["t"] = (df["date"] - df["date"].min()).dt.days
    X["series"] = df["series_id"].astype("category").cat.codes
    return X


def dml_lift(df, n_splits=5, seed=0):
    X = _controls(df)
    y = np.log1p(df["sales"].to_numpy())
    d = df["promo"].to_numpy().astype(float)
    y_res, d_res = np.zeros_like(y), np.zeros_like(d)

    # Cross-fitting: each row's prediction comes from models that never saw that row.
    for train, test in KFold(n_splits, shuffle=True, random_state=seed).split(X):
        sales_model = HistGradientBoostingRegressor(max_iter=300, random_state=seed,
                                                    categorical_features=["series"])
        promo_model = HistGradientBoostingClassifier(max_iter=300, random_state=seed,
                                                     categorical_features=["series"])
        sales_model.fit(X.iloc[train], y[train])
        promo_model.fit(X.iloc[train], d[train])
        y_res[test] = y[test] - sales_model.predict(X.iloc[test])              # unexplained sales
        d_res[test] = d[test] - promo_model.predict_proba(X.iloc[test])[:, 1]  # "surprise" promos

    rows = []
    cats = df["category"].to_numpy()
    for cat in sorted(np.unique(cats)):
        m = cats == cat
        theta = np.sum(d_res[m] * y_res[m]) / np.sum(d_res[m] ** 2)   # residual-on-residual slope
        psi = (y_res[m] - theta * d_res[m]) * d_res[m]
        se = np.sqrt(np.mean(psi ** 2)) / np.mean(d_res[m] ** 2) / np.sqrt(m.sum())
        rows.append(_lift_row(cat, theta, se))
    return pd.DataFrame(rows).set_index("category")


def compare(df):
    reg, dml = regression_lift(df), dml_lift(df)
    table = pd.DataFrame({
        "naive": naive_lift(df),
        "regression": reg["lift"],
        "dml": dml["lift"],
        "dml_lo95": dml["lo95"],
        "dml_hi95": dml["hi95"],
    })
    if "true_lift" in df:
        table.insert(0, "true_lift", df.groupby("category")["true_lift"].first())
    return table.round(3)
