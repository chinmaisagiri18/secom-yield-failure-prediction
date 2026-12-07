"""Leak-free feature preparation. Every step is fitted on training lots only.

1. Drop sensors missing in more than `max_missing` of lots.
2. Drop sensors that are constant (or nearly) across lots.
3. Drop one of each pair of sensors correlated above `max_corr`.
4. Add a missing-value indicator for sensors that are sometimes missing
   (a sensor that did not report can itself be a signal), then impute the median.
5. Scale (needed by the logistic model; harmless for trees).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class SensorScreen(BaseEstimator, TransformerMixin):
    """Keep sensors that report often enough, vary, and are not near-duplicates."""

    def __init__(self, max_missing: float = 0.5, min_unique: int = 2, max_corr: float = 0.95):
        self.max_missing = max_missing
        self.min_unique = min_unique
        self.max_corr = max_corr

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        miss = X.isna().mean()
        keep = miss[miss <= self.max_missing].index
        nun = X[keep].nunique(dropna=True)
        std = X[keep].std()
        keep = [c for c in keep if nun[c] >= self.min_unique and std[c] > 1e-12]
        corr = X[keep].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        drop = {c for c in upper.columns if (upper[c] > self.max_corr).any()}
        self.kept_ = [c for c in keep if c not in drop]
        self.report_ = {
            "sensors_in": X.shape[1],
            "dropped_missing": int((miss > self.max_missing).sum()),
            "dropped_constant": int(len(miss[miss <= self.max_missing]) - len(keep)),
            "dropped_correlated": len(drop),
            "sensors_kept": len(self.kept_),
        }
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.kept_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.kept_, dtype=object)


def preprocessor(max_missing=0.5, max_corr=0.95) -> Pipeline:
    return Pipeline([
        ("screen", SensorScreen(max_missing=max_missing, max_corr=max_corr)),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
