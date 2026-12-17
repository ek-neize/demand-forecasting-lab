"""Global multi-horizon quantile forecaster in PyTorch."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class NNConfig:
    lookback: int = 56            # days of history the model sees
    horizon: int = 28             # days it predicts
    quantiles: tuple = (0.1, 0.5, 0.9)
    hidden: int = 256
    dropout: float = 0.1
    epochs: int = 25
    batch_size: int = 256
    lr: float = 1e-3
    patience: int = 4
    seed: int = 0


def feature_groups(cfg, n_categories):
    """Where each input group sits inside the 179-number feature vector."""
    sizes = [
        ("past_sales", cfg.lookback),
        ("past_promo", cfg.lookback),
        ("future_promo", cfg.horizon),
        ("future_holiday", cfg.horizon),
        ("day_of_week", 7),
        ("category", n_categories),
        ("level", 1),
    ]
    out, start = {}, 0
    for name, n in sizes:
        out[name] = slice(start, start + n)
        start += n
    return out


def build_features(panel, s, t0, cfg):
    """Features for product s, forecasting days t0 .. t0+horizon-1. Returns (x, level)."""
    L, H = cfg.lookback, cfg.horizon
    past = np.log1p(panel.Y[s, t0 - L : t0])       # only days BEFORE t0
    level = past.mean()
    dow = np.zeros(7)
    dow[panel.dow[t0]] = 1                          # one-hot: e.g. Wednesday -> [0,0,1,0,0,0,0]
    cat = np.zeros(len(panel.categories))
    cat[panel.category_idx[s]] = 1
    x = np.concatenate([
        past - level,
        panel.P[s, t0 - L : t0],
        panel.P[s, t0 : t0 + H],                    # planned promos (known in advance)
        panel.holiday[t0 : t0 + H],
        dow,
        cat,
        [level / 5.0],                              # rough scaling so it's near 0-1
    ])
    return x.astype(np.float32), float(level)


def build_dataset(panel, end, cfg, stride=1):
    """All training windows whose answers finish before `end`. No leakage past the cutoff."""
    X, Y, T0 = [], [], []
    for t0 in range(cfg.lookback, end - cfg.horizon + 1, stride):
        for s in range(panel.Y.shape[0]):
            x, level = build_features(panel, s, t0, cfg)
            X.append(x)
            Y.append(np.log1p(panel.Y[s, t0 : t0 + cfg.horizon]) - level)
            T0.append(t0)
    return np.stack(X), np.stack(Y).astype(np.float32), np.array(T0)



class QuantileMLP(nn.Module):
    def __init__(self, n_in, cfg):
        super().__init__()
        self.h, self.q = cfg.horizon, len(cfg.quantiles)
        self.net = nn.Sequential(
            nn.Linear(n_in, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.horizon * self.q),
        )

    def forward(self, x):                         # -> [batch, horizon, quantiles]
        return self.net(x).view(-1, self.h, self.q)


def quantile_loss(pred, y, quantiles):
    diff = y.unsqueeze(-1) - pred                 # error for each quantile
    return torch.maximum(quantiles * diff, (quantiles - 1) * diff).mean()


class GlobalForecaster:
    def __init__(self, cfg=None):
        self.cfg = cfg or NNConfig()
        self.model = None
        self.history = []                         # validation loss per epoch

    def fit(self, panel, end, verbose=False):
        cfg = self.cfg
        torch.manual_seed(cfg.seed)               # same seed -> same results every run
        rng = np.random.default_rng(cfg.seed)
        X, Y, T0 = build_dataset(panel, end, cfg)

        # Time-ordered split: the most recent 10% of origins are for validation.
        split_t = np.quantile(T0, 0.9)
        tr, va = T0 < split_t, T0 >= split_t
        Xtr, Ytr = torch.from_numpy(X[tr]), torch.from_numpy(Y[tr])
        Xva, Yva = torch.from_numpy(X[va]), torch.from_numpy(Y[va])
        qs = torch.tensor(cfg.quantiles)

        self.model = QuantileMLP(X.shape[1], cfg)
        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        best, best_state, bad = np.inf, None, 0

        for epoch in range(cfg.epochs):
            self.model.train()                    # dropout ON
            perm = rng.permutation(len(Xtr))
            for b in range(0, len(perm), cfg.batch_size):
                idx = perm[b : b + cfg.batch_size]
                opt.zero_grad()                   # clear last batch's gradients
                loss = quantile_loss(self.model(Xtr[idx]), Ytr[idx], qs)
                loss.backward()                   # backpropagation
                opt.step()                        # nudge the weights

            self.model.eval()                     # dropout OFF for evaluation
            with torch.no_grad():
                val = quantile_loss(self.model(Xva), Yva, qs).item()
            self.history.append({"epoch": epoch, "val_loss": val})
            if verbose:
                print(f"epoch {epoch:2d}  val_loss={val:.4f}")

            if val < best - 1e-5:                 # improved -> save a copy
                best, bad = val, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:                                 # no improvement -> lose patience
                bad += 1
                if bad >= cfg.patience:
                    break

        self.model.load_state_dict(best_state)    # keep the best epoch, not the last
        self.model.eval()
        return self

    def predict(self, panel, t0):
        """Forecast all products from day t0. Returns sales quantiles [products, horizon, 3]."""
        feats = [build_features(panel, s, t0, self.cfg) for s in range(panel.Y.shape[0])]
        X = torch.from_numpy(np.stack([f[0] for f in feats]))
        levels = np.array([f[1] for f in feats])[:, None, None]
        with torch.no_grad():
            out = self.model(X).numpy()
        out = np.sort(out, axis=-1)               # make sure P10 <= P50 <= P90
        return np.clip(np.expm1(out + levels), 0, None)   # undo normalising and the log
