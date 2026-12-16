"""Fit prediction corrections on earlier, strictly out-of-time sales."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
from torch import nn

from . import data
from .hedonic import HedonicModel, _forecast, _month


# Months since January 2021. Cover June 2024 through May 2025 exactly once.
# Freeze summer and November–December, then refit monthly in January–May.
WINDOWS = ((41, 4), (45, 1), (46, 2), (48, 1), (49, 1), (50, 1), (51, 1), (52, 1))


class History:
    def __init__(self, train, with_list):
        self.sites = train.groupby(["latitude", "longitude"]).size()
        if with_list:
            rows = pd.DataFrame(dict(month=_month(train.date_sold), apt=train.lot_front.isna(),
                                     kind=train.house_type_name,
                                     ratio=np.log(train.sold_price) - np.log(train.list_price)))
            self.segment = rows.groupby(["apt", "month"]).ratio.median().unstack()
            self.kind = rows.groupby(["kind", "month"]).ratio.agg(["median", "size"]).unstack()

    def inputs(self, homes, valuation, anchor=None):
        p, correction, tree = valuation.predict_parts(homes)
        apt = tree.is_apt.to_numpy()
        ft = tree.square_feet.fillna(1200).clip(lower=1).to_numpy()
        site = pd.MultiIndex.from_frame(homes[["latitude", "longitude"]])
        count = self.sites.reindex(site, fill_value=0).to_numpy()
        area = np.log(ft / 1000)
        base = np.column_stack([area, area**2, apt, np.log1p(count) / 3, tree.ranged,
                                tree.bedrooms, tree.washrooms, p - np.log(ft) - 6.6,
                                p - 13.6, correction * 50])
        values = dict(base=np.nan_to_num(base), p=p, apt=apt,
                      community=homes.community.to_numpy(), kind=homes.house_type_name.to_numpy())
        if anchor is None:
            return values

        # Shrink sparse monthly type medians towards the wider segment.
        segment = self.segment.reindex(apt).fillna(self.segment.median()).fillna(0).to_numpy()
        kind = self.kind.reindex(homes.house_type_name)
        n = kind["size"].fillna(0).to_numpy()
        history = segment + np.nan_to_num(kind["median"].to_numpy() - segment) * (n / (n + 180))
        steps = np.clip(_month(homes.date_listed) - valuation.cutoff + 1, 1, valuation.horizon_months)
        ratio = _forecast(history, steps, 1)
        model = np.log(anchor.predict(homes))
        seasonal = np.log(homes.list_price.to_numpy()) + ratio
        reference = .6 * model + .4 * seasonal
        gap = p - reference
        mult = np.where(apt, np.clip((1000 / ft)**1.15, .35, 1.3),
                        np.clip((2150 / ft)**.6, .45, 1.1))
        blend = reference + .34 * mult * gap / np.maximum(1, (abs(gap) / .20)**1.5)
        u = gap / .12
        v = np.column_stack([u, np.clip(u, -1, 1), u * np.exp(-.5 * u**2),
                             np.tanh(u / 1.7), (model - seasonal) * 30, ratio * 12])
        listed = np.column_stack([v, v * apt[:, None], v * area[:, None],
                                  v * area[:, None]**2, values["base"]])
        return dict(**values, listed=listed, reference=reference, blend=blend)


def historical_inputs(train, anchor_factory):
    months = _month(train.date_sold)
    first = WINDOWS[0][0]
    last = sum(WINDOWS[-1]) - 1
    if months.max() < last or (months < first).sum() < 1000:
        return
    for cutoff, horizon in WINDOWS:
        past = train[months < cutoff]
        future = train[(months >= cutoff) & (months < cutoff + horizon)]
        if future.empty:
            continue
        valuation = HedonicModel(horizon).fit(past)
        anchor = anchor_factory("list_aware").fit(past) if anchor_factory else None
        history = History(past, anchor is not None)
        track = "list_aware" if anchor is not None else "off_market"
        inputs = history.inputs(data.hide_answers(future, track), valuation, anchor)
        yield dict(**inputs, cut=np.full(len(future), cutoff), y=np.log(future.sold_price.to_numpy()))


def fit_calibration(train, anchor_factory=None):
    frames = list(historical_inputs(train, anchor_factory))
    if len(frames) < 2:
        return None
    return Calibration({k: np.concatenate([f[k] for f in frames]) for k in frames[0]})


class Calibration:
    def __init__(self, f):
        residual = pd.Series(f["y"] - f["p"])
        centered = residual - residual.groupby([f["cut"], f["apt"]]).transform("median")
        self.off = ResidualNetworks(f, "base", centered.to_numpy())
        if "listed" in f:
            target = f["y"] - f["reference"]
            self.listed = ResidualNetworks(f, "listed", target)
            self.tree = HistGradientBoostingRegressor(
                learning_rate=.065, max_iter=80, max_leaf_nodes=9, min_samples_leaf=150,
                l2_regularization=6, early_stopping=False, random_state=1,
            ).fit(f["listed"], target)

    def off_market(self, f):
        return f["p"] + self.off.predict(f)

    def list_aware(self, f):
        adjusted = f["reference"] + self.tree.predict(f["listed"])
        neural = f["reference"] + self.listed.predict(f)
        return .75 * neural + .125 * (adjusted + f["blend"])


class _Network(nn.Module):
    def __init__(self, sizes, width):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(n + 1, 4, padding_idx=0) for n in sizes)
        self.layers = nn.Sequential(
            nn.Linear(width + 8, 32), nn.SiLU(), nn.Dropout(.15),
            nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1),
        )

    def forward(self, x, codes):
        vectors = [layer(code) for layer, code in zip(self.embeddings, codes)]
        return self.layers(torch.cat([x, *vectors], 1)).flatten()


class ResidualNetworks:
    """Average small CPU networks with independent initializations."""

    def __init__(self, f, key, target):
        self.key = key
        self.levels = {k: pd.Index(pd.unique(f[k])) for k in ("community", "kind")}
        self.mean = f[key].mean(axis=0)
        self.scale = f[key].std(axis=0) + 1e-5
        x, codes = self.encode(f)
        y = torch.tensor(target * 10, dtype=torch.float32)
        self.models = []
        # Restore the caller's CPU random state after fitting.
        with torch.random.fork_rng(devices=[]):
            for seed in (14, 23, 42, 55, 71):
                torch.random.default_generator.manual_seed(seed)
                model = _Network([len(v) for v in self.levels.values()], x.shape[1])
                optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
                for _ in range(14):
                    for i in torch.randperm(len(y)).split(256):
                        optimizer.zero_grad()
                        prediction = model(x[i], [code[i] for code in codes])
                        loss = nn.functional.smooth_l1_loss(prediction, y[i], beta=.6)
                        loss.backward()
                        optimizer.step()
                self.models.append(model.eval())

    def encode(self, f):
        # Code zero maps an unseen community or type to a zero vector.
        x = np.clip((f[self.key] - self.mean) / self.scale, -4, 4)
        codes = [torch.tensor(v.get_indexer(f[k]) + 1) for k, v in self.levels.items()]
        return torch.tensor(x, dtype=torch.float32), codes

    @torch.no_grad()
    def predict(self, f):
        x, codes = self.encode(f)
        return np.mean([model(x, codes).numpy() / 10 for model in self.models], axis=0)
