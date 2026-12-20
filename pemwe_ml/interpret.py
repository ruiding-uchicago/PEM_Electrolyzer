"""Black-box interpretation of fitted models (train.FittedModel). Computed on the training rows.

importance      built-in importance (trees) or permutation importance, normalised to sum 100
shap_values     SHAP Explanation on the imputed inputs (or PCA / t-SNE components) + mean |SHAP| (sum 100)
weights         per-model weights max(CV score, 0) for combining several algorithms
combine         weighted mean of importances / H matrices across models
pdp2d           two-feature partial dependence on a grid
h_statistic     Friedman-Popescu H: pairwise (second order) and total (first order)
surrogate_tree  decision tree trained on a model's predictions; fidelity on train and test rows
tbrfa           minimal-depth importance and interaction coefficients of a random forest
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn import tree as sktree
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import GridSearchCV

from . import config, train


def _inputs(fm, part="train") -> pd.DataFrame:
    """Imputed input columns (table units) of the training or test rows."""
    X, _ = fm.rows(part)
    return pd.DataFrame(fm.pipeline.named_steps["impute"].transform(X), columns=X.columns, index=X.index)


def _explained(fm, part="train"):
    """(frame, estimator) for importance and SHAP.

    Without a reducer: imputed inputs in table units and the rest of the pipeline (scale + model).
    With PCA / t-SNE: the components and the model step.
    """
    red = fm.pipeline.named_steps["reduce"]
    if red == "passthrough":
        return _inputs(fm, part), fm.pipeline[1:]
    X, _ = fm.rows(part)
    Z = fm.pipeline[:-1].transform(X)
    names = ([f"pc{i + 1}" for i in range(Z.shape[1])] if hasattr(red, "components_")
             else list(red.get_feature_names_out()))
    return pd.DataFrame(Z, columns=names, index=X.index), fm.pipeline[-1]


def _f(fm):
    p = fm.pipeline
    return (lambda X: p.predict_proba(X)[:, 1]) if fm.kind == "clf" else p.predict


def _norm(v, names) -> pd.Series:
    v = np.abs(np.asarray(v, dtype=float))
    return pd.Series(100 * v / v.sum() if v.sum() > 0 else v, index=names)


def importance(fm, method: str = "builtin", n_repeats: int | None = None) -> pd.Series:
    """'builtin': feature_importances_ (XGB gain, LGBM split, CatBoost PredictionValuesChange,
    sklearn impurity); models without it (ANN) fall back to 'permutation' (drop of R2 / ROC AUC on
    the training rows when a column is shuffled)."""
    Z, est = _explained(fm)
    model = fm.pipeline[-1]
    if method == "builtin" and hasattr(model, "feature_importances_"):
        return _norm(model.feature_importances_, Z.columns)
    _, y = fm.rows("train")
    r = permutation_importance(est, Z.to_numpy(), y.to_numpy(), scoring=config.SCORING[fm.kind],
                               n_repeats=n_repeats or config.INTERPRET["permutation_repeats"])
    return _norm(np.clip(r.importances_mean, 0, None), Z.columns)


def shap_values(fm, max_rows: int | None = None):
    """(Explanation, importance). TreeSHAP for tree models, permutation SHAP otherwise.
    Classification values refer to the positive class."""
    import shap
    Z, est = _explained(fm)
    if max_rows and len(Z) > max_rows:
        Z = Z.sample(max_rows)
    model, ex = fm.pipeline[-1], None
    if est is model or fm.pipeline.named_steps["scale"] == "passthrough":   # Z is what the model step sees
        try:
            ex = shap.TreeExplainer(model)(Z, check_additivity=False)
        except Exception:  # AdaBoost and other models outside TreeSHAP
            ex = None
    if ex is None:
        f = (lambda A: est.predict_proba(A)[:, 1]) if fm.kind == "clf" else est.predict
        ex = shap.Explainer(f, shap.maskers.Independent(Z, max_samples=config.INTERPRET["shap_background"]), algorithm="permutation")(Z, silent=True)
    if ex.values.ndim == 3:
        ex = ex[..., 1]
    return ex, _norm(np.abs(ex.values).mean(0), Z.columns)


def weights(fitted: dict) -> pd.Series:
    """max(mean CV score, 0) per model (R2 for regression, ROC AUC for classification)."""
    return pd.Series({k: max(m.cv[config.SCORING[m.kind]][0], 0.0) for k, m in fitted.items()})


def combine(values: dict, w: pd.Series):
    """Weighted mean of Series / DataFrames keyed like `w`."""
    w = w[list(values)]
    return sum(values[k] * w[k] for k in values) / w.sum()


def weighted_importance(fitted: dict, method: str = "builtin") -> dict:
    """Score-weighted importance across models (e.g. the nine algorithms of one task x feature set).

    importance: per-model table (sum 100 per row); weights: max(CV score, 0); weighted_mean: weighted mean
    importance; rank: per-model ranks (1 = most important); weighted_rank: weighted mean of those ranks.
    """
    get = (lambda m: shap_values(m)[1]) if method == "shap" else (lambda m: importance(m, method))
    table = pd.DataFrame({k: get(m) for k, m in fitted.items()}).T
    w = weights(fitted)
    if w.sum() <= 0:
        w = pd.Series(1.0, index=w.index)
    rank = table.rank(axis=1, ascending=False)
    return {"importance": table, "weights": w, "weighted_mean": combine({k: table.loc[k] for k in table.index}, w),
            "rank": rank, "weighted_rank": combine({k: rank.loc[k] for k in rank.index}, w)}


def _grid(x, n, lo, hi):
    u = np.unique(x)
    return u if len(u) <= n else np.linspace(*np.quantile(x, [lo, hi]), n)


def pdp2d(fm, f1: str, f2: str, n_grid: int | None = None) -> pd.DataFrame:
    """Average prediction over the training rows with (f1, f2) set to each grid point."""
    X = _inputs(fm)
    n = n_grid or config.INTERPRET["pdp_grid"]
    lo, hi = config.INTERPRET["pdp_percentiles"]
    g1, g2 = _grid(X[f1], n, lo, hi), _grid(X[f2], n, lo, hi)
    f, out = _f(fm), np.empty((len(g1), len(g2)))
    for i, a in enumerate(g1):
        Z = pd.concat([X] * len(g2), ignore_index=True)
        Z[f1] = a
        Z[f2] = np.repeat(g2, len(X))
        out[i] = f(Z).reshape(len(g2), len(X)).mean(1)
    return pd.DataFrame(out, index=pd.Index(g1, name=f1), columns=pd.Index(g2, name=f2))


def _pd_at_rows(f, X, cols):
    """Centred partial dependence on `cols`, evaluated at every row's own values of `cols`."""
    n = len(X)
    Z = pd.concat([X] * n, ignore_index=True)
    Z[list(cols)] = np.repeat(X[list(cols)].to_numpy(), n, axis=0)
    pd_ = f(Z).reshape(n, n).mean(1)
    return pd_ - pd_.mean()


def h_statistic(fm, features=None, n_rows: int | None = None) -> dict:
    """Friedman H on a row sample of the training data.

    pairwise H_jk = sqrt(sum[PD_jk - PD_j - PD_k]^2 / sum PD_jk^2); total H_j uses f, PD_j, PD_-j.
    Cost ~ (2p + p(p-1)/2) * rows^2 predictions.
    """
    X = _inputs(fm)
    n = n_rows or config.INTERPRET["h_rows"]
    if len(X) > n:
        X = X.sample(n)
    X = X.reset_index(drop=True)
    feats = list(features or X.columns)
    f = _f(fm)
    single = {c: _pd_at_rows(f, X, [c]) for c in feats}
    H = pd.DataFrame(np.nan, index=feats, columns=feats)
    for a, b in itertools.combinations(feats, 2):
        pab = _pd_at_rows(f, X, [a, b])
        den = np.sum(pab ** 2)
        H.loc[a, b] = H.loc[b, a] = np.sqrt(np.sum((pab - single[a] - single[b]) ** 2) / den) if den > 0 else np.nan
    fx = f(X)
    fx = fx - fx.mean()
    total = {}
    for c in feats:
        rest = _pd_at_rows(f, X, [o for o in X.columns if o != c])
        den = np.sum(fx ** 2)
        total[c] = np.sqrt(np.sum((fx - single[c] - rest) ** 2) / den) if den > 0 else np.nan
    return {"pairwise": H, "total": pd.Series(total)}


def surrogate_tree(fm) -> dict:
    """Decision tree fitted to the model's predictions on the training rows (CV-tuned depth).
    Fidelity = agreement with the model (accuracy or R2) on train and test rows."""
    Xtr, Xte = _inputs(fm, "train"), _inputs(fm, "test")
    ytr, yte = fm.pipeline.predict(fm.rows("train")[0]), fm.pipeline.predict(fm.rows("test")[0])
    clf = fm.kind == "clf"
    est = sktree.DecisionTreeClassifier() if clf else sktree.DecisionTreeRegressor()
    grid = dict(config.INTERPRET["surrogate_grid"])
    if clf:
        grid["criterion"] = list(config.INTERPRET["surrogate_criterion_clf"])
    if clf and len(np.unique(ytr)) < 2:
        raise ValueError("the model predicts a single class on the training rows")
    search = GridSearchCV(est, grid, cv=train.folds(pd.Series(ytr), None, fm.kind), n_jobs=config.N_JOBS).fit(Xtr, ytr)
    t = search.best_estimator_
    score = accuracy_score if clf else r2_score
    return {"tree": t, "params": search.best_params_, "rules": sktree.export_text(t, feature_names=list(Xtr.columns)),
            "fidelity_train": score(ytr, t.predict(Xtr)), "fidelity_test": score(yte, t.predict(Xte))}


def tbrfa(fm) -> dict:
    """Tree-based random-forest feature importance and interaction analysis.

    For root variable b and variable a, per tree: if a splits inside the maximal subtree rooted at
    the topmost b split, add (D - dd)/D, where D is the tree depth and dd the depth of the first a
    split below b minus one. rho[b, a] = sum over trees / number of trees using a.
    Returns per-feature minimal-depth statistics, the rho matrix and the normalised edge list.
    """
    forest = fm.pipeline[-1]
    if not hasattr(forest, "estimators_"):
        raise ValueError("tbrfa needs a forest model (algorithm RF)")
    names = list(_explained(fm)[0].columns)
    p = len(names)
    num, used_count, root_count = np.zeros((p, p)), np.zeros(p), np.zeros(p)
    min_depths = []
    for est in np.ravel(forest.estimators_):
        t = est.tree_
        depth, parent = np.zeros(t.node_count, int), np.full(t.node_count, -1)
        for i in range(t.node_count):
            for c in (t.children_left[i], t.children_right[i]):
                if c != -1:
                    depth[c], parent[c] = depth[i] + 1, i
        D = max(depth.max(), 1)
        feat = t.feature
        md = np.full(p, np.nan)
        for j in range(p):
            nodes = np.where(feat == j)[0]
            if len(nodes):
                md[j] = depth[nodes].min()
        min_depths.append(md)
        used = np.where(~np.isnan(md))[0]
        used_count[used] += 1
        if feat[0] >= 0:
            root_count[feat[0]] += 1
        for b in used:
            r = np.where(feat == b)[0]
            r = r[np.argmin(depth[r])]
            sub, stack = [], [t.children_left[r], t.children_right[r]]
            while stack:
                k = stack.pop()
                if k != -1:
                    sub.append(k)
                    stack += [t.children_left[k], t.children_right[k]]
            sub = np.array(sub, int)
            for a in used:
                hit = sub[feat[sub] == a] if len(sub) else sub
                if len(hit):
                    dd = depth[hit].min() - depth[r] - 1
                    num[b, a] += (D - dd) / D
    rho = pd.DataFrame(num / np.where(used_count > 0, used_count, np.nan)[None, :], index=names, columns=names)
    md = np.array(min_depths)
    imp = pd.DataFrame({"mean_min_depth": np.nanmean(md, axis=0), "no_of_trees": used_count,
                        "times_a_root": root_count,
                        "impurity_importance": _norm(forest.feature_importances_, names).to_numpy()}, index=names)
    v = rho.to_numpy(copy=True)
    np.fill_diagonal(v, np.nan)
    r = pd.DataFrame(v / np.nanmax(v), index=names, columns=names)
    kept = {(b, a): r.loc[b, a] for b, a in itertools.permutations(names, 2)
            if np.isfinite(r.loc[b, a]) and r.loc[b, a] >= config.INTERPRET["tbrfa_edge_min"]}
    edges = {}
    for (b, a), w in kept.items():          # one undirected edge per pair, mean of both directions
        if (a, b) not in edges:
            edges[(b, a)] = (w + kept[(a, b)]) / 2 if (a, b) in kept else w
    edges = pd.DataFrame([(b, a, w) for (b, a), w in edges.items()], columns=["source", "target", "weight"])
    return {"importance": imp, "rho": rho, "edges": edges.sort_values("weight", ascending=False, ignore_index=True)}
