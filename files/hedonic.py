"""Regularized log-price model with a seasonal market index and tree correction."""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import CountVectorizer

from . import features


def _month(dates):
    dates = pd.to_datetime(dates)
    return ((dates.dt.year - 2021) * 12 + dates.dt.month - 1).to_numpy(int)


def _interactions(block, groups):
    """Allow each category to have a different set of coefficients."""
    return sparse.hstack([block.multiply(groups[:, [i]].toarray())
                          for i in range(groups.shape[1])], format="csr")


def _basis(tree):
    """Piecewise linear effects of home size and lot dimensions on log price."""
    def log_ratio(column, reference):
        values = tree[column].to_numpy(float)
        return np.log(np.where(np.isfinite(values) & (values > 0), values / reference, 1.0))

    area = log_ratio("square_feet", 1200)
    front = log_ratio("lot_front", 30)
    depth = log_ratio("lot_depth", 100)

    def hinges(values, knots):
        return np.maximum(values[:, None] - np.array(knots), 0)

    numeric = np.column_stack([
        area, front, depth, tree["bedrooms"] - 2, tree["washrooms"] - 2,
        tree["parking"] - 1, tree["garage"], tree["ranged"],
        hinges(area, [-.75, -.4, 0, .4, .8, 1.25]),
        hinges(front, [-.25, .25, .7]), hinges(depth, [-.4, .1, .5]),
    ])
    return sparse.csr_matrix(np.nan_to_num(numeric)), area


class _Design:
    """Fit category, grid and word dictionaries on training sales only."""

    def __init__(self):
        self.levels = {}
        self.words = None

    def _codes(self, name, keys, fitting):
        if fitting:
            self.levels[name] = pd.Index(pd.unique(keys))
        return self.levels[name].get_indexer(keys)

    def _grid(self, position, width, fitting):
        # Bilinear interpolation shares each sale among its four nearest grid corners.
        unit = (position - [43., -58.]) / width
        node = np.floor(unit).astype(int)
        fraction = unit - node
        keys, weights = [], []
        for i in (0, 1):
            for j in (0, 1):
                keys.append((node[:, 0] + i) * 100000 + node[:, 1] + j)
                weights.append(abs(fraction[:, 0] + i - 1) * abs(fraction[:, 1] + j - 1))
        cols = self._codes(width, np.concatenate(keys), fitting)
        known = cols >= 0
        rows = np.tile(np.arange(len(position)), 4)
        return sparse.csr_matrix((np.concatenate(weights)[known], (rows[known], cols[known])),
                                 shape=(len(position), len(self.levels[width])))

    def _text(self, remarks, sale_months):
        texts = remarks.fillna("").astype(str)
        if sale_months is not None:
            # Freeze the vocabulary at May 2023, before all model selection windows.
            early = texts.iloc[np.flatnonzero(sale_months < 29)]
            if len(early) * .7 >= 300:
                vectorizer = CountVectorizer(
                    ngram_range=(1, 2), binary=True, min_df=300, max_df=.7,
                    dtype=np.float32, token_pattern=r"(?u)\b[a-z]{2,}\b",
                )
                try:
                    vectorizer.fit(early)
                except ValueError as exc:
                    if "empty vocabulary" not in str(exc) and "no terms remain" not in str(exc):
                        raise
                else:
                    self.words = vectorizer
        if self.words is None:
            return sparse.csr_matrix((len(texts), 0))
        return self.words.transform(texts)

    def build(self, homes, sale_months=None):
        fitting = sale_months is not None
        tree = features.residual_features(homes)
        n = len(homes)

        def encode(name, *columns):
            keys = columns[0].astype(str)
            for col in columns[1:]:
                keys = keys + "|" + col.astype(str)
            codes = self._codes(name, keys.to_numpy(), fitting)
            rows = np.flatnonzero(codes >= 0)
            return sparse.csr_matrix((np.ones(len(rows)), (rows, codes[rows])),
                                     shape=(n, len(self.levels[name])))

        kind = tree["house_type_name"]
        # Missing lot frontage distinguishes the apartment-like segment in these data.
        segment = tree["is_apt"]
        community = homes["community"].fillna("Unknown")
        types = encode("type", kind)
        groups = encode("segment", segment)
        areas = encode("community", community)
        local = encode("local", segment, community)
        site = encode("site", homes["latitude"], homes["longitude"])
        site = site.multiply(np.where(segment, 1 / np.sqrt(.45), 1 / np.sqrt(1.4))[:, None])
        basis, size = _basis(tree)
        shape = sparse.hstack([
            encode(column, kind, homes[column])
            for column in ("bedrooms", "washrooms", "garage", "parking_total", "house_style")
        ], format="csr")
        flags = sparse.csr_matrix(tree.filter(regex="^remark_").drop(columns="remark_words").to_numpy(float))
        flags = sparse.hstack([flags, _interactions(flags, groups) * .7], format="csr")
        trend = ((_month(homes["date_listed"]) - 22) / 24)[:, None]
        position = np.column_stack([homes["latitude"], homes["longitude"] * .72])

        # Scaling each block by 1/sqrt(penalty) gives a common unit ridge penalty.
        blocks = [
            (types, .08), (_interactions(basis, types), 6), (shape, 12),
            (encode("house_style", kind, homes["house_style"]), 4),
            (encode("rooms", kind, homes["bedrooms"] * 10 + homes["washrooms"]), 30),
            (areas, .35), (local, 1.7), (encode("type_area", kind, community), 5),
            (flags, 12), (site, 1), (areas.multiply(trend), 50),
            (local.multiply(trend), 120), (local.multiply(size[:, None]), 13),
            (self._text(homes["remarks"], sale_months), 850),
        ]
        for width, penalty in ((.025, .35), (.009, 1.5), (.0035, 5)):
            grid = self._grid(position, width, fitting)
            blocks.append((grid, penalty))
            blocks.append((grid.multiply((~segment.to_numpy())[:, None]), penalty * .7))
        matrix = sparse.hstack([block.tocsr() / np.sqrt(penalty)
                                for block, penalty in blocks], format="csr")
        for column in ("house_type_name", "house_style"):
            if fitting:
                self.levels["tree_" + column] = pd.Index(tree[column].unique())
            tree[column] = pd.Categorical(tree[column], categories=self.levels["tree_" + column])
        return matrix, groups, types, tree


def _ridge(matrix, target, weights, previous=None):
    """Solve the sparse ridge system without materializing its dense Gram matrix."""
    scale = 1 / np.sqrt(matrix.power(2).T @ weights + 1)

    def multiply(x):
        coef = scale * x
        return scale * (matrix.T @ (weights * (matrix @ coef)) + coef)

    system = LinearOperator((len(scale), len(scale)), matvec=multiply, dtype=float)
    # The iteration budget is part of the validated model's regularization.
    initial = None if previous is None else previous / scale
    result, status = cg(system, scale * (matrix.T @ (weights * target)), x0=initial,
                        rtol=2e-6, atol=0, maxiter=150 if initial is None else 55)
    if status < 0 or not np.isfinite(result).all():
        raise ArithmeticError("Hedonic ridge fit failed")
    return result * scale


def _forecast(curves, steps, horizon_months):
    """Apply the typical cumulative change over the same months in past years."""
    last = curves.shape[1] - 1
    rows = np.arange(len(curves))
    changes = []
    for years in (1, 2, 3):
        start = last - 12 * years
        if start >= 0:
            changes.append(curves[rows, start + steps] - curves[:, start])
    if not changes:
        return curves[:, last]
    # Monthly refits use a damped seasonal adjustment. Frozen summer forecasts
    # use the full change, including for homes listed before the forecast origin.
    weight = .5 if horizon_months == 1 else 1.
    return curves[:, last] + weight * np.median(changes, axis=0)


class HedonicModel:
    """Predict log prices from structural effects, a market forecast and residual trees."""

    def __init__(self, horizon_months=1):
        if not 1 <= horizon_months <= 12:
            raise ValueError("Expected a forecast horizon of 1 to 12 months")
        self.horizon_months = horizon_months

    def fit(self, train):
        self.design = _Design()
        sold = _month(train["date_sold"])
        self.cutoff = sold.max() + 1
        first = sold.min()
        months = self.cutoff - first
        matrix, groups, types, tree = self.design.build(train, sold)
        # Sale month indexes historical market effects only. It is never an input at prediction.
        month = sparse.csr_matrix((np.ones(len(train)), (np.arange(len(train)), sold - first)),
                                  shape=(len(train), months))
        full = sparse.hstack([matrix, month, _interactions(month, groups) / 2,
                              _interactions(month, types) / np.sqrt(22)], format="csr")
        target = np.log(train["sold_price"].to_numpy(float))
        self.intercept = target.mean()
        # Allow larger residuals for larger homes. Two robust refits limit outliers.
        area = tree["square_feet"].fillna(1200).clip(lower=1).to_numpy()
        scale = np.where(tree["is_apt"], np.clip((area / 1000)**.8, .88, 2.35),
                         1.32 * np.clip((area / 2400)**.65, 1, 1.8))
        weights = 1.25 / scale**2
        coef = _ridge(full, target - self.intercept, weights)
        for threshold in (.10, .06):
            error = np.abs(target - (self.intercept + full @ coef))
            robust = weights * np.minimum(1, scale * threshold / (error + 1e-10))
            coef = _ridge(full, target - self.intercept, robust, coef)
        self.coef = coef[:matrix.shape[1]]
        self.market = coef[matrix.shape[1]:].reshape(-1, months)
        residual = target - (self.intercept + full @ coef)
        self.correction = HistGradientBoostingRegressor(
            learning_rate=.08, max_leaf_nodes=15, max_iter=125, min_samples_leaf=100,
            l2_regularization=3, random_state=0, early_stopping=False, categorical_features="from_dtype",
        ).fit(tree, residual, sample_weight=robust)
        return self

    def predict_parts(self, homes):
        matrix, groups, types, tree = self.design.build(homes)
        split = 1 + groups.shape[1]
        curves = (self.market[0] + (groups @ self.market[1:split]) / 2
                  + (types @ self.market[split:]) / np.sqrt(22))
        steps = np.clip(_month(homes["date_listed"]) - self.cutoff + 1, 1, self.horizon_months)
        market = _forecast(curves, steps, self.horizon_months)
        correction = self.correction.predict(tree)
        return self.intercept + matrix @ self.coef + market + correction, correction, tree

    def predict_log(self, homes):
        return self.predict_parts(homes)[0]

    def predict(self, homes):
        return np.exp(self.predict_log(homes))
