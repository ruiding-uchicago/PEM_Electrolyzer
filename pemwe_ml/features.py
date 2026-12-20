"""Preprocessing steps placed in front of every model.

impute   IterativeImputer over the input columns
scale    StandardScaler, used for the ANN and before PCA / t-SNE
reduce   PCA or a t-SNE map (TSNEMap) to 2 or 3 components, for the pca*/tsne* feature sets
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from . import config, models


class Imputer(IterativeImputer):
    """IterativeImputer that stays quiet when max_iter is reached before tol."""

    def fit_transform(self, X, y=None, **params):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return super().fit_transform(X, y, **params)


class TSNEMap(BaseEstimator, TransformerMixin):
    """t-SNE embedding of the fitted rows; new rows are placed by distance-weighted kNN
    regression from input space to the fitted map."""

    def __init__(self, n_components=2, perplexity=30.0, learning_rate=500.0, max_iter=1000,
                 init="random", method="barnes_hut", n_neighbors=5):
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.init = init
        self.method = method
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        tsne = TSNE(n_components=self.n_components, perplexity=min(self.perplexity, (len(X) - 1) / 3),
                    learning_rate=self.learning_rate, max_iter=self.max_iter, init=self.init, method=self.method)
        self.embedding_ = tsne.fit_transform(X)
        self.map_ = KNeighborsRegressor(n_neighbors=min(self.n_neighbors, len(X)), weights="distance").fit(X, self.embedding_)
        return self

    def fit_transform(self, X, y=None, **kw):
        return self.fit(X).embedding_

    def transform(self, X):
        return self.map_.predict(np.asarray(X, dtype=float))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"tsne{i + 1}" for i in range(self.n_components)])


def imputer(profile: str = "quick") -> Imputer:
    s = config.IMPUTER[profile]
    est = (ExtraTreesRegressor() if s["estimator"] == "ExtraTrees" else models.make(s["estimator"], "reg"))
    est.set_params(**s["params"])
    return Imputer(estimator=est, initial_strategy=s["initial_strategy"], max_iter=s["max_iter"],
                   tol=s["tol"], skip_complete=True)


def reducer(feature_set: str, profile: str = "quick"):
    """PCA / TSNEMap for pca*/tsne* feature sets, else None."""
    _, kind, n = config.FEATURE_SETS[feature_set]
    if kind == "pca":
        return PCA(n_components=n)
    if kind == "tsne":
        return TSNEMap(n_components=n, n_neighbors=config.TSNE_MAP_NEIGHBORS, **config.TSNE[profile])
    return None


def steps(feature_set: str, algorithm: str, profile: str = "quick") -> list:
    """[(name, transformer)] preceding the model in the pipeline."""
    red = reducer(feature_set, profile)
    scale = StandardScaler() if (red is not None or algorithm == "ANN") else "passthrough"
    return [("impute", imputer(profile)), ("scale", scale), ("reduce", red if red is not None else "passthrough")]
