"""Explainability for the global forecaster.

Two complementary views, aggregated by input group:
- SHAP (GradientExplainer): how much each group pushed each forecast up or down.
- Permutation importance: how much worse the model gets when a group is scrambled.
If both agree, the explanation is more trustworthy.
"""
import numpy as np
import pandas as pd
import torch

from .nn_model import build_dataset, feature_groups, quantile_loss


class MedianForecast(torch.nn.Module):
    """Wrap the model so it returns ONE number per example: the median forecast,
    averaged over the 28 days. SHAP explains a single output at a time."""

    def __init__(self, model, q_index):
        super().__init__()
        self.model, self.q = model, q_index

    def forward(self, x):
        return self.model(x)[:, :, self.q].mean(dim=1, keepdim=True)


def shap_values(fc, X_background, X_explain):
    """SHAP values for each example and each of the 179 inputs. Shape [n_examples, 179]."""
    import shap

    wrapper = MedianForecast(fc.model, list(fc.cfg.quantiles).index(0.5)).eval()
    explainer = shap.GradientExplainer(wrapper, torch.from_numpy(X_background))
    sv = explainer.shap_values(torch.from_numpy(X_explain))
    return np.asarray(sv).reshape(len(X_explain), -1)


def group_importance(fc, panel, end, n_background=200, n_explain=400, seed=0):
    cfg = fc.cfg
    rng = np.random.default_rng(seed)
    X, Y, _ = build_dataset(panel, end, cfg, stride=7)          # weekly origins: plenty, and quicker
    idx = rng.permutation(len(X))
    bg, ex = idx[:n_background], idx[n_background:n_background + n_explain]
    groups = feature_groups(cfg, len(panel.categories))

    # 1) SHAP: average size of each group's contribution
    sv = shap_values(fc, X[bg], X[ex])
    shap_abs = {g: np.abs(sv[:, sl]).sum(axis=1).mean() for g, sl in groups.items()}

    # 2) Permutation: shuffle one group across examples, measure how much the loss rises
    qs = torch.tensor(cfg.quantiles)
    Xe, Ye = torch.from_numpy(X[ex]), torch.from_numpy(Y[ex])
    with torch.no_grad():
        base_loss = quantile_loss(fc.model(Xe), Ye, qs).item()
        perm = {}
        for g, sl in groups.items():
            Xp = Xe.clone()
            Xp[:, sl] = Xp[torch.from_numpy(rng.permutation(len(Xp))), sl]
            perm[g] = quantile_loss(fc.model(Xp), Ye, qs).item() - base_loss

    out = pd.DataFrame({"mean_abs_shap": shap_abs, "permutation_loss_increase": perm})
    out["shap_share"] = out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    return out.sort_values("mean_abs_shap", ascending=False).round(4)
