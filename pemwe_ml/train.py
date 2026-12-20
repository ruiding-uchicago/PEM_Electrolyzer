"""Tune, fit and score models; benchmark algorithms x feature sets.

Each model is a pipeline impute -> scale -> reduce -> model whose hyper-parameters are chosen by k-fold CV
grid search (profile "quick" / "full") or set to the published values (profile "paper").
"""
from __future__ import annotations

import math
import tempfile
import warnings
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, make_scorer, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit, KFold, ParameterGrid,
                                     RandomizedSearchCV, StratifiedGroupKFold, StratifiedKFold, train_test_split)
from sklearn.pipeline import Pipeline

from . import config, data, features, models

_DEFAULT = object()
_SCORERS = {
    "reg": {"r2": "r2", "mse": "neg_mean_squared_error", "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error"},
    "clf": {"roc_auc": "roc_auc", "accuracy": "accuracy", "f1": make_scorer(f1_score, zero_division=0),
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": make_scorer(recall_score, zero_division=0)},
}


@dataclass
class FittedModel:
    task: str
    feature_set: str
    algorithm: str
    profile: str
    groups: str | None
    pipeline: Pipeline
    features: list
    best_params: dict
    cv: dict                       # metric -> (mean, std) over the CV folds of the best configuration
    train: dict                    # metrics on the training rows
    test: dict                     # metrics on the test rows
    train_index: np.ndarray = field(repr=False)
    test_index: np.ndarray = field(repr=False)
    X: pd.DataFrame = field(repr=False, default=None)
    y: pd.Series = field(repr=False, default=None)

    @property
    def kind(self) -> str:
        return config.TASKS[self.task]["kind"]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Target (regression) or P(label = 1) (classification) for new rows.

        Descriptor columns absent from X are imputed like blank cells (with a warning); X must hold at
        least one of self.features.
        """
        missing = [c for c in self.features if c not in X.columns]
        if len(missing) == len(self.features):
            raise ValueError(f"none of the model descriptors found in the input; expected {self.features}")
        if missing:
            warnings.warn(f"descriptors not in the input, imputed: {missing}", stacklevel=2)
        X = X.reindex(columns=self.features).astype(float)
        return self.pipeline.predict_proba(X)[:, 1] if self.kind == "clf" else self.pipeline.predict(X)

    def rows(self, part: str = "train"):
        """(X, y) of the training or test rows of this model."""
        idx = self.train_index if part == "train" else self.test_index
        return self.X.iloc[idx], self.y.iloc[idx]

    def summary(self) -> dict:
        return {"task": self.task, "feature_set": self.feature_set, "algorithm": self.algorithm,
                "profile": self.profile, "groups": self.groups, "n_train": len(self.train_index),
                "n_test": len(self.test_index), "best_params": self.best_params,
                "cv": self.cv, "train": self.train, "test": self.test}

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "FittedModel":
        return joblib.load(path)


def split(y, groups=None, kind: str = "reg"):
    """Row positions (train, test): random (stratified for classification), or grouped by `groups`."""
    ts = config.SPLIT["test_size"]
    idx = np.arange(len(y))
    if groups is None:
        return train_test_split(idx, test_size=ts, stratify=y if kind == "clf" else None)
    if kind == "clf":
        return next(StratifiedGroupKFold(n_splits=max(2, round(1 / ts)), shuffle=True).split(idx, y, groups))
    return next(GroupShuffleSplit(n_splits=1, test_size=ts).split(idx, y, groups))


def folds(y, groups=None, kind: str = "reg", k: int | None = None) -> list:
    """CV folds over the given rows: (Stratified)KFold, or the grouped variants when `groups` is given."""
    k = k or config.SPLIT["cv_folds"]
    idx = np.arange(len(y))
    if groups is None:
        cv = StratifiedKFold(k, shuffle=True) if kind == "clf" else KFold(k, shuffle=True)
    else:
        cv = StratifiedGroupKFold(k, shuffle=True) if kind == "clf" else GroupKFold(k, shuffle=True)
    return list(cv.split(idx, y, groups))


def metrics(y_true, pred, kind: str, proba=None) -> dict:
    """Regression: R2, MAE, MSE, RMSE and Pearson r. Classification: ROC AUC (from probabilities),
    accuracy, precision, recall, F1."""
    y_true = np.asarray(y_true)
    if kind == "reg":
        pred = np.asarray(pred, dtype=float)
        mse = mean_squared_error(y_true, pred)
        r = float(np.corrcoef(y_true, pred)[0, 1]) if np.std(pred) > 0 else float("nan")
        return {"r2": r2_score(y_true, pred), "mae": mean_absolute_error(y_true, pred), "mse": mse,
                "rmse": math.sqrt(mse), "r": r, "n": int(len(y_true))}
    auc = roc_auc_score(y_true, proba) if len(np.unique(y_true)) == 2 else float("nan")
    return {"roc_auc": auc, "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0), "f1": f1_score(y_true, pred, zero_division=0),
            "n": int(len(y_true)), "positives": int(y_true.sum())}


def _prefixed(grid):
    if isinstance(grid, list):
        return [_prefixed(g) for g in grid]
    return {f"model__{k}": v for k, v in grid.items()}


def _search(pipe, algorithm, kind, profile, cv, n_jobs, feature_set, task):
    grid = _prefixed(models.grid(algorithm, kind, profile, feature_set, task))
    kw = dict(scoring=_SCORERS[kind], refit=config.SCORING[kind], cv=cv, n_jobs=n_jobs)
    n_iter = config.SEARCH_ITER.get(algorithm) if profile == "full" else None
    if n_iter and len(ParameterGrid(grid)) > n_iter:
        return RandomizedSearchCV(pipe, grid, n_iter=n_iter, **kw)
    return GridSearchCV(pipe, grid, **kw)


def _cv_summary(search, kind) -> dict:
    res, i = search.cv_results_, search.best_index_
    out = {}
    for m, s in _SCORERS[kind].items():
        sign = -1.0 if isinstance(s, str) and s.startswith("neg_") else 1.0
        out[m] = (float(sign * res[f"mean_test_{m}"][i]), float(res[f"std_test_{m}"][i]))
    return out


def _predict(pipe, X, kind):
    if kind == "clf":
        return pipe.predict(X), pipe.predict_proba(X)[:, 1]
    return pipe.predict(X), None


def fit(task: str, feature_set: str = "selected", algorithm: str = "GB", profile: str = "quick",
        groups=_DEFAULT, split_index=None, cv_folds=None, cache: str | None = None,
        n_jobs: int | None = None, df=None) -> FittedModel:
    """Tune (or set the published hyper-parameters), refit and score one model.

    profile: "quick" | "full" | "paper". groups: optional column for grouped partitions
    (default config.SPLIT["groups"]). df: DataFrame or CSV path in place of the shipped table.
    split_index=(train, test) and cv_folds pass in given partitions (see benchmark).
    """
    data._check(task, config.TASKS, "task")
    kind = config.TASKS[task]["kind"]
    groups = config.SPLIT["groups"] if groups is _DEFAULT else groups
    models.require(algorithm)
    if profile == "paper":
        models.published(task, feature_set, algorithm)
    X, y, g = data.task_data(task, feature_set, groups, df)
    tr, te = split_index if split_index is not None else split(y, g, kind)
    Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
    cv = cv_folds or folds(ytr, None if g is None else g[tr], kind)
    n_jobs = config.N_JOBS if n_jobs is None else n_jobs
    with tempfile.TemporaryDirectory() as tmp:
        steps = features.steps(feature_set, algorithm, profile) + [("model", models.make(algorithm, kind))]
        pipe = Pipeline(steps, memory=cache or tmp)
        search = _search(pipe, algorithm, kind, profile, cv, n_jobs, feature_set, task)
        search.fit(Xtr, ytr)
        best = search.best_estimator_
        best.set_params(memory=None)
    p_tr, s_tr = _predict(best, Xtr, kind)
    p_te, s_te = _predict(best, Xte, kind)
    params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    return FittedModel(task, feature_set, algorithm, profile, groups, best, list(X.columns), params,
                       _cv_summary(search, kind), metrics(ytr, p_tr, kind, s_tr), metrics(yte, p_te, kind, s_te),
                       np.asarray(tr), np.asarray(te), X, y)


def benchmark(task: str, feature_sets=("full", "selected"), algorithms=None, profile: str = "quick",
              groups=_DEFAULT, n_jobs: int | None = None, df=None):
    """Every algorithm x feature set on the same row partition and CV folds.

    Returns (table, {(feature_set, algorithm): FittedModel}). The table has CV mean/std, train and test
    metrics and best_params per model; a model whose optional package is missing (or that has no published
    setting under profile "paper") is skipped with a warning and listed with the reason in column `skipped`.
    """
    algorithms = algorithms or config.ALGORITHMS
    data._check(task, config.TASKS, "task")
    kind = config.TASKS[task]["kind"]
    groups = config.SPLIT["groups"] if groups is _DEFAULT else groups
    table = data.load(config.TASKS[task]["table"], df)
    _, y, g = data.task_data(task, "full", groups, table)
    tr, te = split(y, g, kind)
    cv = folds(y.iloc[tr], None if g is None else g[tr], kind)
    fitted, rows = {}, []
    with tempfile.TemporaryDirectory() as cache:
        for fs in feature_sets:
            for alg in algorithms:
                try:
                    m = fit(task, fs, alg, profile, groups, (tr, te), cv, cache, n_jobs, table)
                except (ImportError, LookupError) as e:
                    warnings.warn(f"skipped {fs}/{alg}: {e}", stacklevel=2)
                    rows.append({"feature_set": fs, "algorithm": alg, "skipped": str(e)})
                    continue
                fitted[(fs, alg)] = m
                row = {"feature_set": fs, "algorithm": alg, "skipped": ""}
                row.update({f"cv_{k}_mean": v[0] for k, v in m.cv.items()})
                row.update({f"cv_{k}_std": v[1] for k, v in m.cv.items()})
                row.update({f"train_{k}": v for k, v in m.train.items()})
                row.update({f"test_{k}": v for k, v in m.test.items()})
                row["best_params"] = m.best_params
                rows.append(row)
    if not fitted:
        raise RuntimeError("no model was fitted: " + "; ".join(r["skipped"] for r in rows))
    return pd.DataFrame(rows), fitted
