"""The nine algorithms: estimator factories and search-grid assembly.

LGBM LightGBM | XGB XGBoost | CAT CatBoost | GB gradient boosting | RF random forest |
ET single extremely randomised tree | DT decision tree | ADA AdaBoost | ANN PyTorch MLP (ann.py).
Search grids live in config.py (GRIDS / GRID_VARIANTS / QUICK_GRIDS); published settings in PAPER_PARAMS.
"""
from __future__ import annotations

import importlib.util

from sklearn import ensemble, tree

from . import config

_PACKAGE = {"LGBM": "lightgbm", "XGB": "xgboost", "CAT": "catboost", "ANN": "torch"}
_EXTRA = {"ANN": "ann"}


def _lgbm(kind):
    import lightgbm
    cls = lightgbm.LGBMRegressor if kind == "reg" else lightgbm.LGBMClassifier
    return cls(subsample_freq=1, n_jobs=1, verbose=-1)


def _xgb(kind):
    import xgboost
    cls = xgboost.XGBRegressor if kind == "reg" else xgboost.XGBClassifier
    return cls(n_jobs=1, verbosity=0)


def _cat(kind):
    import catboost
    cls = catboost.CatBoostRegressor if kind == "reg" else catboost.CatBoostClassifier
    return cls(thread_count=1, verbose=0, allow_writing_files=False)


def _ann(kind):
    from .ann import TorchMLPClassifier, TorchMLPRegressor
    return TorchMLPRegressor() if kind == "reg" else TorchMLPClassifier()


_FACTORIES = {
    "LGBM": _lgbm, "XGB": _xgb, "CAT": _cat, "ANN": _ann,
    "GB": lambda k: ensemble.GradientBoostingRegressor() if k == "reg" else ensemble.GradientBoostingClassifier(),
    "RF": lambda k: ensemble.RandomForestRegressor() if k == "reg" else ensemble.RandomForestClassifier(),
    "ET": lambda k: tree.ExtraTreeRegressor() if k == "reg" else tree.ExtraTreeClassifier(),
    "DT": lambda k: tree.DecisionTreeRegressor() if k == "reg" else tree.DecisionTreeClassifier(),
    "ADA": lambda k: ensemble.AdaBoostRegressor() if k == "reg" else ensemble.AdaBoostClassifier(),
}


def require(name: str) -> None:
    """Raise ImportError if the package behind algorithm `name` is not installed."""
    pkg = _PACKAGE.get(name)
    if pkg and importlib.util.find_spec(pkg) is None:
        hint = f" (`pip install 'pemwe-ml[{_EXTRA[name]}]'`)" if name in _EXTRA else ""
        raise ImportError(f"{name} needs the package {pkg!r}{hint}")


def make(name: str, kind: str = "reg"):
    """Unfitted estimator for algorithm `name` ('reg' or 'clf')."""
    require(name)
    return _FACTORIES[name](kind)


def strategy(feature_set: str) -> str:
    """'full', 'selected' or 'reduced' (PCA / t-SNE feature sets)."""
    _, reducer, _ = config.FEATURE_SETS[feature_set]
    return "reduced" if reducer else feature_set


def published(task: str, feature_set: str, name: str) -> dict:
    """Published hyper-parameters of one model (config.PAPER_PARAMS); LookupError if none is recorded."""
    try:
        return dict(config.PAPER_PARAMS[(task, feature_set)][name])
    except KeyError:
        raise LookupError(f"no published setting for {name} on {task} / {feature_set}") from None


def grid(name: str, kind: str = "reg", profile: str = "quick", feature_set: str = "selected", task: str | None = None):
    """Search grid (dict, or list of dicts) for one algorithm.

    profile 'full': the study's grid for this feature strategy; 'quick': config.QUICK_GRIDS;
    'paper': the single published configuration of `task` (config.PAPER_PARAMS).
    """
    if profile == "paper":
        return {k: [v] for k, v in published(task, feature_set, name).items()}
    if profile == "full":
        g = {k: list(v) for k, v in config.GRIDS[kind][name].items()}
        for k, v in config.GRID_VARIANTS.get((kind, strategy(feature_set)), {}).get(name, {}).items():
            if v is None:
                g.pop(k, None)
            else:
                g[k] = list(v)
    else:
        g = {k: list(v) for k, v in config.QUICK_GRIDS[kind][name].items()}
    if name == "LGBM" and "rf" in g.get("boosting_type", []):
        rf = {**g, "boosting_type": ["rf"], "subsample": [s for s in g.get("subsample", [0.8]) if s < 1]}
        gb = {**g, "boosting_type": [b for b in g["boosting_type"] if b != "rf"]}
        return [x for x in (gb, rf) if x["boosting_type"] and x.get("subsample", [1])]
    return g
