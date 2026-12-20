"""All settings of the PEMWE MEA workflow, in one place.

Sections: tasks | feature sets | CV | preprocessing | algorithms & search grids | published settings |
interpretation stages | ANN | interpretation | mining.
Profiles: "full" = the search grids of the study (SI Tables S3 and S4), "quick" = small grids for
interactive use, "paper" = the published hyper-parameters of each task x feature set x algorithm.
"""

# ---------------------------------------------------------------- tasks
# kind: "reg" (regression) or "clf" (binary label = target <op> threshold).
TASKS = {
    **{f"j{v}": {"table": "current_density", "target": f"j{v}", "kind": "reg"}
       for v in ("1.5", "1.6", "1.7", "1.8", "1.9", "2.0")},           # current density, A cm-2
    "j2.0_over2": {"table": "current_density", "target": "j2.0", "kind": "clf", "label": (">", 2.0)},
    "log_decay": {"table": "durability", "target": "decay_rate", "kind": "reg", "transform": "log10"},
    "decay_under10": {"table": "durability", "target": "decay_rate", "kind": "clf", "label": ("<", 10)},
    "decay_under50": {"table": "durability", "target": "decay_rate", "kind": "clf", "label": ("<", 50)},
    "decay_under100": {"table": "durability", "target": "decay_rate", "kind": "clf", "label": ("<", 100)},
}
DECAY_LOG_FLOOR = 1.0   # uV h-1; log10 target uses max(decay_rate, floor)

# ---------------------------------------------------------------- feature sets
FULL = [  # 21 MEA design and test descriptors (references/data.md)
    "temperature", "pressure", "flow_rate", "active_area",
    "ir_wt", "ru_wt", "o_wt", "c_wt", "supported", "ic_anode",
    "pt_wt", "ic_cathode", "anode_loading", "cathode_loading", "gde",
    "membrane_thickness", "ew",
    "stab_j_min", "stab_j_max", "stab_period", "stab_time",
]
SELECTED = {  # core descriptors from the weighted importance of the full-feature models (constant lists)
    "current_density": ["temperature", "flow_rate", "active_area", "ir_wt", "ru_wt", "o_wt",
                        "ic_anode", "pt_wt", "ic_cathode", "anode_loading", "cathode_loading",
                        "membrane_thickness", "ew"],
    "durability": ["temperature", "flow_rate", "active_area", "ir_wt", "ru_wt", "o_wt",
                   "ic_anode", "pt_wt", "ic_cathode", "anode_loading", "cathode_loading",
                   "membrane_thickness", "ew", "stab_j_max", "stab_time"],
}
# name -> (input columns, reducer, n_components); reducers act on the standardised full set
FEATURE_SETS = {
    "full": ("full", None, None),
    "selected": ("selected", None, None),
    "pca2": ("full", "pca", 2), "pca3": ("full", "pca", 3),
    "tsne2": ("full", "tsne", 2), "tsne3": ("full", "tsne", 3),
}

# ---------------------------------------------------------------- cross-validation
SPLIT = {"test_size": 0.15, "cv_folds": 5, "groups": None}   # groups: optional column for grouped partitions
SCORING = {"reg": "r2", "clf": "roc_auc"}          # model-selection metric inside CV
N_JOBS = -1

# ---------------------------------------------------------------- preprocessing
# IterativeImputer settings; "full" / "paper" are the settings of the study (CatBoost, 400 trees).
IMPUTER = {"full": {"estimator": "CAT", "params": {"n_estimators": 400},
                    "initial_strategy": "most_frequent", "max_iter": 10, "tol": 1e-3},
           "quick": {"estimator": "ExtraTrees", "params": {"n_estimators": 30},
                     "initial_strategy": "most_frequent", "max_iter": 5, "tol": 1e-3}}
TSNE = {"full": {"perplexity": 30, "learning_rate": 500, "max_iter": 10000, "init": "random", "method": "exact"},
        "quick": {"perplexity": 30, "learning_rate": 500, "max_iter": 1000, "init": "random", "method": "barnes_hut"}}
IMPUTER["paper"], TSNE["paper"] = IMPUTER["full"], TSNE["full"]
TSNE_MAP_NEIGHBORS = 5   # new rows are placed in a fitted t-SNE map by distance-weighted kNN

# ---------------------------------------------------------------- algorithms & search grids
# The grids are the search space of the study (SI Tables S3 and S4).
ALGORITHMS = ["LGBM", "XGB", "CAT", "GB", "RF", "ET", "DT", "ADA", "ANN"]
LR = [0.001, 0.002, 0.004, 0.005, 0.006, 0.008, 0.01, 0.02, 0.04, 0.05, 0.06, 0.08,
      0.1, 0.12, 0.14, 0.15, 0.16, 0.18, 0.2, 0.4, 0.5, 0.6, 0.8, 1]
_SUB = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1]
_REG = [0, 0.001, 0.01, 0.0001, 0.00001]
_TREE = {"max_depth": [5, 6, 7, 8, 9, 10, 11, None], "splitter": ["best", "random"]}
_MAXF = {"reg": [1.0, "sqrt", "log2"], "clf": ["sqrt", "log2"]}   # max_features; 1.0 = all features
_GB_CRIT = ["friedman_mse", "squared_error"]

# Grids of the selected-feature models; GRID_VARIANTS lists what differs for the other strategies.
GRIDS = {
    "reg": {
        "LGBM": {"boosting_type": ["gbdt", "rf"], "learning_rate": LR, "n_estimators": [50, 100, 200, 400],
                 "max_depth": [5, 7, 9, 11, 13, -1], "subsample": _SUB, "reg_alpha": _REG, "reg_lambda": _REG},
        "XGB": {"booster": ["gbtree"], "learning_rate": LR, "n_estimators": [50, 100, 200, 400],
                "max_depth": [5, 7, 9, 11, 13], "subsample": _SUB, "reg_alpha": _REG, "reg_lambda": _REG},
        "CAT": {"learning_rate": LR, "n_estimators": [50, 100, 200, 400], "boosting_type": ["Plain"],
                "max_depth": [5, 7, 9, 11], "subsample": [s for s in _SUB if s != 0.45], "reg_lambda": _REG},
        "GB": {"learning_rate": LR, "n_estimators": [50, 100, 200, 400], "criterion": _GB_CRIT,
               "max_features": _MAXF["reg"], "loss": ["squared_error", "absolute_error", "huber", "quantile"],
               "max_depth": [3, 5, 7, 9, 11, 13, 16]},
        "RF": {"n_estimators": [50, 100, 200, 400], "criterion": ["squared_error", "absolute_error"],
               "max_features": _MAXF["reg"], "max_depth": [3, 5, 7, 9, 11, None]},
        "ET": {**_TREE, "max_features": _MAXF["reg"], "criterion": ["squared_error", "absolute_error"]},
        "DT": {**_TREE, "max_features": _MAXF["reg"], "criterion": ["squared_error", "absolute_error"]},
        "ADA": {"n_estimators": [50, 100, 200, 400], "learning_rate": LR, "loss": ["linear", "square", "exponential"]},
        "ANN": {"neurons": [200, 300, 400, 500, 600, 700, 800, 900], "dropout": [0, 0.1, 0.2, 0.3, 0.4, 0.5],
                "batch_size": [16, 24, 32], "l2": [0, 0.0001, 0.001],
                "lr": [0.0005, 0.00075, 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.02],
                "epochs": [100, 200, 300, 400, 500, 600, 700]},
    },
    "clf": {
        "LGBM": {"boosting_type": ["gbdt", "rf"], "learning_rate": LR, "n_estimators": [50, 100, 200, 400],
                 "max_depth": [5, 7, 9, 11, 13, -1], "subsample": _SUB, "reg_alpha": _REG, "reg_lambda": _REG},
        "XGB": {"booster": ["gbtree"], "learning_rate": LR, "n_estimators": [100, 200, 400],
                "max_depth": [5, 7, 9, 11, 13], "subsample": _SUB, "reg_alpha": _REG, "reg_lambda": _REG},
        "CAT": {"learning_rate": [v for v in LR if v <= 0.5], "n_estimators": [50, 100, 200, 400],
                "boosting_type": ["Plain"], "max_depth": [5, 7, 9, 11],
                "subsample": [0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1], "reg_lambda": _REG},
        "GB": {"learning_rate": LR, "n_estimators": [50, 100, 200, 400], "criterion": _GB_CRIT,
               "max_features": _MAXF["clf"], "loss": ["log_loss", "exponential"],
               "max_depth": [3, 5, 7, 9, 11, 13, 16]},
        "RF": {"n_estimators": [50, 100, 200, 400], "criterion": ["gini", "entropy"],
               "max_features": _MAXF["clf"], "max_depth": [3, 5, 7, 9, 11, None]},
        "ET": {**_TREE, "max_features": _MAXF["clf"], "criterion": ["gini", "entropy"]},
        "DT": {**_TREE, "max_features": _MAXF["clf"], "criterion": ["gini", "entropy"]},
        "ADA": {"n_estimators": [50, 100, 200, 400, 800], "learning_rate": LR},
        "ANN": {"neurons": [100, 200, 400, 600, 800], "dropout": [0, 0.25, 0.5], "batch_size": [8, 16, 32],
                "l2": [0, 0.0001, 0.001], "activation": ["sigmoid", "tanh", "relu", "softsign"],
                "epochs": [100, 200, 300, 400, 500, 600, 700]},
    },
}
_LR_HI = [0.5, 0.6, 0.7, 0.82, 0.84, 0.86, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1, 1.02, 1.04, 1.06,
          1.08, 1.1, 1.12, 1.14, 1.16, 1.18, 1.2, 1.3, 1.4, 1.5]
_STEP2 = [round(0.3 + 0.02 * i, 2) for i in range(21)]          # 0.30, 0.32, ..., 0.70
# (kind, strategy) -> {algorithm: {option: values}}; strategy "full" or "reduced" (pca*/tsne*).
# An option set to None is left at the library default.
GRID_VARIANTS = {
    ("clf", "full"): {
        "LGBM": {"learning_rate": _LR_HI, "max_depth": [5, 7, 9, 11, -1],
                 "subsample": [0.3, 0.35, 0.4] + [round(0.41 + 0.01 * i, 2) for i in range(20)] + [0.65, 0.7]},
        "XGB": {"learning_rate": _STEP2, "n_estimators": [50, 100, 200, 400], "max_depth": [5, 7, 9, 11, 16],
                "subsample": [0.6, 0.65, 0.7, 0.8, 0.85, 0.9, 0.95, 1]},
        "CAT": {"learning_rate": [0.001, 0.0025, 0.005, 0.0075, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1],
                "subsample": [s for s in _SUB if s != 0.45]},
        "GB": {"learning_rate": [0.2, 0.25] + _STEP2, "n_estimators": None, "max_depth": [3, 5, 7, 9, 11, 16]},
        "RF": {"n_estimators": [10, 50, 100, 200, 400]},
        "ADA": {"n_estimators": [30, 40, 50, 100, 200], "learning_rate": _LR_HI},
    },
    ("clf", "reduced"): {
        "XGB": {"max_depth": [5, 7, 9, 11, 13, None]},
        "CAT": {"max_depth": [5, 7, 9, 11, None], "subsample": [s for s in _SUB if s != 0.45]},
    },
    ("reg", "full"): {
        "GB": {"n_estimators": None, "max_depth": [3, 5, 7, 9, 11, 16]},
        "RF": {"n_estimators": [10, 50, 100, 200, 400]},
    },
}
SEARCH_ITER = {"ANN": 60}   # sampled configurations per search (others: exhaustive grid)

QUICK_GRIDS = {
    "reg": {
        "LGBM": {"n_estimators": [200], "learning_rate": [0.05, 0.1], "max_depth": [7]},
        "XGB": {"n_estimators": [200], "learning_rate": [0.05, 0.1], "max_depth": [7]},
        "CAT": {"n_estimators": [200], "learning_rate": [0.05, 0.1], "max_depth": [5]},
        "GB": {"n_estimators": [200], "learning_rate": [0.05, 0.1], "max_depth": [5], "max_features": ["sqrt"]},
        "RF": {"n_estimators": [200], "max_features": ["sqrt", 1.0]},
        "ET": {"max_depth": [7, None], "max_features": [1.0]},
        "DT": {"max_depth": [7, None], "max_features": [1.0]},
        "ADA": {"n_estimators": [100], "learning_rate": [0.1, 1]},
        "ANN": {"neurons": [200], "dropout": [0.1], "batch_size": [32], "l2": [0.0001], "lr": [0.001], "epochs": [200]},
    },
    "clf": {
        "LGBM": {"n_estimators": [200], "learning_rate": [0.05, 0.1], "max_depth": [7]},
        "XGB": {"n_estimators": [200], "learning_rate": [0.05, 0.1], "max_depth": [7]},
        "CAT": {"n_estimators": [200], "learning_rate": [0.05, 0.1], "max_depth": [5]},
        "GB": {"n_estimators": [200], "learning_rate": [0.05, 0.1], "max_depth": [5], "max_features": ["sqrt"]},
        "RF": {"n_estimators": [200], "max_features": ["sqrt"]},
        "ET": {"max_depth": [7, None], "max_features": ["sqrt"]},
        "DT": {"max_depth": [7, None], "max_features": ["sqrt"]},
        "ADA": {"n_estimators": [100], "learning_rate": [0.1, 1]},
        "ANN": {"neurons": [200], "dropout": [0.25], "batch_size": [16], "l2": [0.0001],
                "activation": ["relu"], "epochs": [200]},
    },
}


# ---------------------------------------------------------------- published settings ("paper" profile)
# Tuned hyper-parameters of the 594 models of the study (SI table of optimized hyper-parameter
# combinations). Options that are not listed keep the library default.
# profile="paper" fits these values directly; a combination without an entry is skipped.
def _drop(**kw):
    return {k: v for k, v in kw.items() if v is not None}


def _lgbm(lr, d, n, a, l, ss): return {"boosting_type": "gbdt", "learning_rate": lr, "max_depth": d, "n_estimators": n, "reg_alpha": a, "reg_lambda": l, "subsample": ss, "subsample_freq": 0}
def _xgb(lr, d, n, a, l, ss): return {"booster": "gbtree", "learning_rate": lr, "max_depth": d, "n_estimators": n, "reg_alpha": a, "reg_lambda": l, "subsample": ss}
def _cat(lr, d, n, l, ss, bt="Plain"): return _drop(learning_rate=lr, max_depth=d, n_estimators=n, reg_lambda=l, subsample=ss, boosting_type=bt)
def _gb(crit, lr, loss, d, mf, n): return _drop(criterion=crit, learning_rate=lr, loss=loss, max_depth=d, max_features=mf, n_estimators=n)
def _rf(crit, d, mf, n): return {"criterion": crit, "max_depth": d, "max_features": mf, "n_estimators": n}
def _tree(crit, d, mf, split): return {"criterion": crit, "max_depth": d, "max_features": mf, "splitter": split}
def _ada(lr, n, loss=None): return _drop(learning_rate=lr, n_estimators=n, loss=loss)
def _mlp(neurons, epochs, dropout, batch, l2, act, lr=None): return _drop(neurons=neurons, epochs=epochs, dropout=dropout, batch_size=batch, l2=l2, activation=act, lr=lr)


PAPER_PARAMS = {   # (task, feature_set) -> {algorithm: params}
    # ---- full
    ("j1.5", "full"): {"LGBM": _lgbm(0.6, 5, 100, 0, 0.0001, 0.4), "XGB": _xgb(0.15, 7, 200, 0.01, 0.01, 0.9),
        "CAT": _cat(0.06, 11, 200, 0.01, 0.4), "GB": _gb(None, 0.18, "huber", 11, 1.0, None),
        "RF": _rf("absolute_error", None, 1.0, 400), "ET": _tree("absolute_error", None, 1.0, "best"),
        "DT": _tree("absolute_error", None, 1.0, "best"), "ADA": _ada(0.2, 50, "exponential"),
        "ANN": _mlp(300, 650, 0, 16, 0, "relu", 0.0075)},
    ("j1.6", "full"): {"LGBM": _lgbm(0.14, -1, 100, 0.01, 0.01, 0.4), "XGB": _xgb(0.06, 11, 100, 0.01, 0.0001, 0.45),
        "CAT": _cat(0.05, 5, 400, 0.01, 0.4), "GB": _gb("friedman_mse", 0.12, "huber", 5, "sqrt", None),
        "RF": _rf("absolute_error", None, "sqrt", 400), "ET": _tree("squared_error", 8, 1.0, "best"),
        "DT": _tree("squared_error", 8, 1.0, "best"), "ADA": _ada(0.12, 100, "exponential"),
        "ANN": _mlp(400, 300, 0, 16, 0.0001, "relu", 0.00075)},
    ("j1.7", "full"): {"LGBM": _lgbm(0.15, 11, 100, 0.001, 0.001, 0.4), "XGB": _xgb(0.1, 7, 100, 0.001, 0.0001, 0.4),
        "CAT": _cat(0.14, 9, 50, 0.001, 0.55), "GB": _gb("friedman_mse", 0.08, "huber", 7, "sqrt", None),
        "RF": _rf("squared_error", 11, 1.0, 50), "ET": _tree("absolute_error", 8, 1.0, "best"),
        "DT": _tree("absolute_error", 8, 1.0, "best"), "ADA": _ada(0.002, 100, "linear"),
        "ANN": _mlp(250, 300, 0, 16, 0, "relu", 0.005)},
    ("j1.8", "full"): {"LGBM": _lgbm(0.16, 7, 400, 1e-05, 0.01, 0.4), "XGB": _xgb(0.05, 13, 100, 0, 0.0001, 0.4),
        "CAT": _cat(0.05, 7, 400, 0.01, 0.4), "GB": _gb("squared_error", 0.08, "squared_error", 5, "sqrt", None),
        "RF": _rf("squared_error", None, "sqrt", 50), "ET": _tree("squared_error", 9, 1.0, "random"),
        "DT": _tree("squared_error", 9, 1.0, "random"), "ADA": _ada(0.2, 50, "exponential"),
        "ANN": _mlp(750, 450, 0.1, 16, 0, "relu", 0.005)},
    ("j1.9", "full"): {"LGBM": _lgbm(0.16, 9, 100, 0.01, 0.01, 0.4), "XGB": _xgb(0.06, 13, 50, 0.01, 1e-05, 0.45),
        "CAT": _cat(0.12, 11, 100, 0.001, 0.6), "GB": _gb("friedman_mse", 0.05, "squared_error", 9, "sqrt", None),
        "RF": _rf("absolute_error", None, "sqrt", 100), "ET": _tree("squared_error", 11, 1.0, "best"),
        "DT": _tree("squared_error", 11, 1.0, "best"), "ADA": _ada(0.16, 100, "exponential"),
        "ANN": _mlp(550, 350, 0.3, 16, 0, "relu", 0.0075)},
    ("j2.0", "full"): {"LGBM": _lgbm(0.2, -1, 100, 0.0001, 0.01, 0.4), "XGB": _xgb(0.06, 13, 100, 0.01, 0.001, 0.4),
        "CAT": _cat(0.12, 9, 50, 0.01, 1), "GB": _gb("friedman_mse", 0.5, "huber", 3, "sqrt", None),
        "RF": _rf("absolute_error", None, 1.0, 400), "ET": _tree("squared_error", 10, 1.0, "best"),
        "DT": _tree("squared_error", 10, 1.0, "best"), "ADA": _ada(0.18, 100, "exponential"),
        "ANN": _mlp(950, 750, 0.2, 16, 0.0001, "relu", 0.001)},
    ("j2.0_over2", "full"): {"LGBM": _lgbm(0.7, 7, 50, 0, 0.001, 0.3), "XGB": _xgb(0.36, 5, 50, 0.0001, 0.001, 1),
        "CAT": _cat(0.1, 5, 50, 0.01, 0.9, None), "GB": _gb("friedman_mse", 0.3, "log_loss", 9, "sqrt", None),
        "RF": _rf("gini", None, "sqrt", 50), "ET": _tree("entropy", None, "sqrt", "random"),
        "DT": _tree("entropy", None, "sqrt", "random"), "ADA": _ada(0.88, 100),
        "ANN": _mlp(800, 500, 0, 16, 0, "tanh")},
    ("log_decay", "full"): {"LGBM": _lgbm(0.06, 5, 200, 1e-05, 0.0001, 0.4),
        "XGB": _xgb(0.16, 13, 50, 0.001, 1e-05, 0.55), "CAT": _cat(0.16, 7, 50, 0.01, 0.6),
        "GB": _gb(None, 0.14, "absolute_error", 16, "sqrt", None), "RF": _rf("absolute_error", 7, 1.0, 10),
        "ET": _tree("absolute_error", 7, 1.0, "random"), "DT": _tree("absolute_error", 7, 1.0, "random"),
        "ADA": _ada(0.06, 50, "exponential"), "ANN": _mlp(700, 550, 0.4, 16, 0.0001, "relu", 0.025)},
    ("decay_under10", "full"): {"LGBM": _lgbm(0.054, 5, 100, 0, 0, 0.3), "XGB": _xgb(0.02, 5, 100, 0, 0, 0.78),
        "CAT": _cat(1, 7, 50, 0.0001, 1, None), "GB": _gb(None, 0.005, "log_loss", 11, "sqrt", None),
        "RF": _rf("gini", 7, "sqrt", 10), "ET": _tree("entropy", 6, "sqrt", "random"),
        "DT": _tree("entropy", 6, "sqrt", "random"), "ADA": _ada(0.007, 200),
        "ANN": _mlp(800, 600, 0.5, 32, 0.0001, "sigmoid")},
    ("decay_under50", "full"): {"LGBM": _lgbm(0.044, 5, 100, 0, 0, 0.3), "XGB": _xgb(0.5, 7, 50, 0, 0, 1),
        "CAT": _cat(0.5, 5, 50, 0.01, 0.8, None), "GB": _gb(None, 0.0082, "log_loss", 16, "sqrt", None),
        "RF": _rf("gini", 3, "sqrt", 200), "ET": _tree("gini", 7, "sqrt", "best"),
        "DT": _tree("gini", 7, "sqrt", "best"), "ADA": _ada(0.005, 30),
        "ANN": _mlp(100, 700, 0.5, 32, 0.0001, "relu")},
    ("decay_under100", "full"): {"LGBM": _lgbm(0.048, 5, 200, 0.01, 0.01, 0.3),
        "XGB": _xgb(0.03, 5, 50, 0.001, 0.001, 0.35), "CAT": _cat(0.1, 9, 50, 0.01, 0.6, None),
        "GB": _gb("friedman_mse", 1.08, "exponential", 5, "sqrt", None), "RF": _rf("entropy", 3, "sqrt", 10),
        "ET": _tree("entropy", 9, "sqrt", "best"), "DT": _tree("entropy", 9, "sqrt", "best"), "ADA": _ada(0.048, 200),
        "ANN": _mlp(400, 100, 0, 16, 0.0001, "sigmoid")},
    # ---- selected
    ("j1.5", "selected"): {"LGBM": _lgbm(0.4, 5, 100, 0.01, 0.01, 0.4), "XGB": _xgb(0.06, 7, 200, 0.01, 0.001, 0.7),
        "CAT": _cat(None, 13, None, 0.01, 0.8), "GB": _gb(None, 0.08, "huber", 11, "sqrt", 50),
        "RF": _rf("absolute_error", None, "sqrt", 200), "ET": _tree("absolute_error", 9, 1.0, "best"),
        "DT": _tree("absolute_error", 9, 1.0, "best"), "ADA": _ada(0.06, 200, "exponential"),
        "ANN": _mlp(200, 150, 0, 16, 0, "relu", 0.0025)},
    ("j1.6", "selected"): {"LGBM": _lgbm(0.16, 5, 100, 0.01, 0.01, 0.4), "XGB": _xgb(0.06, 9, 100, 1e-05, 0.01, 0.4),
        "CAT": _cat(None, 11, None, 0.001, 0.65), "GB": _gb("squared_error", 0.04, "squared_error", 5, "sqrt", 200),
        "RF": _rf("squared_error", None, "sqrt", 400), "ET": _tree("squared_error", 9, 1.0, "random"),
        "DT": _tree("squared_error", 9, 1.0, "random"), "ADA": _ada(0.06, 200, "exponential"),
        "ANN": _mlp(800, 550, 0.3, 16, 0.0001, "relu", 0.0075)},
    ("j1.7", "selected"): {"LGBM": _lgbm(0.06, -1, 200, 0, 0.01, 0.4), "XGB": _xgb(0.05, 11, 100, 0.01, 0.001, 0.4),
        "CAT": _cat(None, 11, None, 1e-05, 0.65), "GB": _gb("friedman_mse", 0.1, "huber", 5, "sqrt", 100),
        "RF": _rf("absolute_error", None, "sqrt", 100), "ET": _tree("absolute_error", None, 1.0, "random"),
        "DT": _tree("absolute_error", None, 1.0, "random"), "ADA": _ada(0.002, 100, "linear"),
        "ANN": _mlp(700, 750, 0, 16, 0, "relu", 0.005)},
    ("j1.8", "selected"): {"LGBM": _lgbm(0.12, 7, 400, 1e-05, 0.01, 0.4), "XGB": _xgb(0.02, 11, 200, 0, 1e-05, 0.4),
        "CAT": _cat(None, 11, None, 0.01, 0.85), "GB": _gb("friedman_mse", 0.1, "squared_error", 5, "sqrt", 100),
        "RF": _rf("absolute_error", None, "sqrt", 200), "ET": _tree("squared_error", 10, 1.0, "best"),
        "DT": _tree("squared_error", 10, 1.0, "best"), "ADA": _ada(0.2, 200, "exponential"),
        "ANN": _mlp(200, 750, 0.3, 24, 0, "relu", 0.005)},
    ("j1.9", "selected"): {"LGBM": _lgbm(0.14, 13, 100, 0.0001, 0.01, 0.4),
        "XGB": _xgb(0.01, 9, 400, 0.001, 0.0001, 0.5), "CAT": _cat(None, 11, None, 1e-05, 0.45),
        "GB": _gb("squared_error", 0.04, "squared_error", 7, "sqrt", 200),
        "RF": _rf("squared_error", None, "sqrt", 100), "ET": _tree("squared_error", 10, 1.0, "random"),
        "DT": _tree("squared_error", 10, 1.0, "random"), "ADA": _ada(0.12, 400, "exponential"),
        "ANN": _mlp(700, 450, 0.2, 16, 0, "relu", 0.005)},
    ("j2.0", "selected"): {"LGBM": _lgbm(0.15, 9, 100, 0, 0, 0.4), "XGB": _xgb(0.12, 13, 100, 0.0001, 1e-05, 0.4),
        "CAT": _cat(None, 11, None, 0.001, 0.4), "GB": _gb("friedman_mse", 0.08, "huber", 3, "sqrt", 400),
        "RF": _rf("absolute_error", None, 1.0, 400), "ET": _tree("squared_error", 11, 1.0, "random"),
        "DT": _tree("squared_error", 11, 1.0, "random"), "ADA": _ada(0.12, 100, "exponential"),
        "ANN": _mlp(200, 750, 0, 32, 0, "relu", 0.0005)},
    ("j2.0_over2", "selected"): {"LGBM": _lgbm(1, 7, 200, 0.0001, 1e-05, 0.4),
        "XGB": _xgb(0.12, 13, 200, 0.0001, 1e-05, 0.4), "CAT": _cat(0.18, 11, 200, 1e-05, 0.55),
        "GB": _gb("friedman_mse", 0.6, "log_loss", 9, "sqrt", 50), "RF": _rf("gini", 7, "sqrt", 200),
        "ET": _tree("entropy", None, "sqrt", "random"), "DT": _tree("entropy", None, "sqrt", "random"),
        "ADA": _ada(0.5, 200), "ANN": _mlp(600, 300, 0.25, 32, 0.001, "relu")},
    ("log_decay", "selected"): {"LGBM": _lgbm(0.06, 5, 200, 1e-05, 0.0001, 0.4),
        "XGB": _xgb(0.15, 13, 200, 0.0001, 0.001, 0.55), "CAT": _cat(None, 11, None, 0, 0.65),
        "GB": _gb("squared_error", 0.1, "quantile", 11, "sqrt", 400), "RF": _rf("squared_error", 9, "sqrt", 50),
        "ET": _tree("squared_error", 5, 1.0, "random"), "DT": _tree("squared_error", 5, 1.0, "random"),
        "ADA": _ada(0.04, 50, "linear"), "ANN": _mlp(400, 350, 0, 16, 0.001, "relu", 0.02)},
    ("decay_under10", "selected"): {"LGBM": _lgbm(0.02, 5, 200, 0.01, 0, 0.4),
        "XGB": _xgb(0.5, 9, 100, 0.001, 0.01, 0.85), "CAT": _cat(0.001, 5, 50, 0, 0.4),
        "GB": _gb("friedman_mse", 0.001, "log_loss", 3, "sqrt", 50), "RF": _rf("gini", 5, "sqrt", 50),
        "ET": _tree("entropy", 9, "sqrt", "best"), "DT": _tree("entropy", 9, "sqrt", "best"), "ADA": _ada(0.002, 800),
        "ANN": _mlp(800, 700, 0.5, 32, 0.0001, "sigmoid")},
    ("decay_under50", "selected"): {"LGBM": _lgbm(0.12, 5, 50, 0, 0, 0.4),
        "XGB": _xgb(0.6, 5, 100, 0.01, 0.001, 0.55), "CAT": _cat(0.001, 7, 50, 0, 0.9),
        "GB": _gb("friedman_mse", 0.18, "log_loss", 7, "sqrt", 400), "RF": _rf("gini", 3, "sqrt", 200),
        "ET": _tree("entropy", 10, "sqrt", "random"), "DT": _tree("entropy", 10, "sqrt", "random"),
        "ADA": _ada(0.001, 50), "ANN": _mlp(800, 500, 0.5, 32, 0.0001, "tanh")},
    ("decay_under100", "selected"): {"LGBM": _lgbm(0.15, 5, 100, 0, 0, 0.4), "XGB": _xgb(0.15, 7, 200, 0, 0.01, 0.4),
        "CAT": _cat(0.5, 7, 200, 0, 0.8), "GB": _gb("friedman_mse", 0.002, "exponential", 3, "sqrt", 400),
        "RF": _rf("gini", 7, "sqrt", 50), "ET": _tree("gini", 7, "sqrt", "best"),
        "DT": _tree("gini", 7, "sqrt", "best"), "ADA": _ada(0.01, 800),
        "ANN": _mlp(800, 400, 0.5, 32, 0.001, "softsign")},
    # ---- pca2
    ("j1.5", "pca2"): {"LGBM": _lgbm(0.15, 13, 100, 0.0001, 0.001, 0.4),
        "XGB": _xgb(0.08, 5, 100, 1e-05, 0.0001, 0.7), "CAT": _cat(None, 5, None, 0.01, 0.4),
        "GB": _gb("friedman_mse", 0.01, "squared_error", 16, "sqrt", 100),
        "RF": _rf("absolute_error", None, "sqrt", 100), "ET": _tree("squared_error", 6, 1.0, "best"),
        "DT": _tree("squared_error", 6, 1.0, "best"), "ADA": _ada(0.01, 50, "exponential"),
        "ANN": _mlp(300, 150, 0, 32, 0, "relu", 0.00075)},
    ("j1.6", "pca2"): {"LGBM": _lgbm(0.18, 7, 200, 0.0001, 0.0001, 0.4),
        "XGB": _xgb(0.02, 7, 200, 0.001, 0.0001, 0.4), "CAT": _cat(None, 5, None, 0.0001, 0.4),
        "GB": _gb("friedman_mse", 0.15, "squared_error", 3, "sqrt", 100),
        "RF": _rf("absolute_error", None, "sqrt", 200), "ET": _tree("squared_error", None, 1.0, "random"),
        "DT": _tree("squared_error", None, 1.0, "random"), "ADA": _ada(0.14, 50, "linear"),
        "ANN": _mlp(900, 150, 0, 24, 0, "relu", 0.02)},
    ("j1.7", "pca2"): {"LGBM": _lgbm(0.16, 9, 200, 0.0001, 0.0001, 0.4), "XGB": _xgb(0.02, 11, 100, 0.001, 0.01, 0.4),
        "CAT": _cat(None, 5, None, 0, 0.4), "GB": _gb("friedman_mse", 0.16, "squared_error", 5, "sqrt", 50),
        "RF": _rf("absolute_error", None, "sqrt", 100), "ET": _tree("squared_error", 8, 1.0, "best"),
        "DT": _tree("squared_error", 8, 1.0, "best"), "ADA": _ada(0.18, 50, "linear"),
        "ANN": _mlp(700, 150, 0, 16, 0, "relu", 0.02)},
    ("j1.8", "pca2"): {"LGBM": _lgbm(0.02, 5, 400, 0.01, 1e-05, 0.4), "XGB": _xgb(0.05, 5, 100, 1e-05, 0.01, 0.6),
        "CAT": _cat(None, 5, None, 0.01, 0.4), "GB": _gb("friedman_mse", 0.12, "squared_error", 3, 1.0, 100),
        "RF": _rf("absolute_error", 9, 1.0, 50), "ET": _tree("absolute_error", 8, "sqrt", "best"),
        "DT": _tree("absolute_error", 8, "sqrt", "best"), "ADA": _ada(0.15, 100, "exponential"),
        "ANN": _mlp(900, 150, 0.1, 24, 0, "relu", 0.00075)},
    ("j1.9", "pca2"): {"LGBM": _lgbm(0.06, 13, 400, 0.001, 0.0001, 0.4),
        "XGB": _xgb(0.01, 5, 400, 0.0001, 0.001, 0.75), "CAT": _cat(None, 5, None, 0.0001, 0.4),
        "GB": _gb("friedman_mse", 0.06, "squared_error", 3, "sqrt", 400), "RF": _rf("squared_error", 11, "sqrt", 50),
        "ET": _tree("squared_error", 7, 1.0, "best"), "DT": _tree("squared_error", 7, 1.0, "best"),
        "ADA": _ada(0.16, 100, "exponential"), "ANN": _mlp(700, 750, 0, 24, 0, "relu", 0.01)},
    ("j2.0", "pca2"): {"LGBM": _lgbm(0.18, 11, 100, 0.0001, 0.01, 0.4), "XGB": _xgb(0.008, 9, 400, 0.01, 1e-05, 0.4),
        "CAT": _cat(None, 5, None, 0.001, 0.4), "GB": _gb(None, 0.05, "huber", 7, 1.0, 50),
        "ET": _tree("squared_error", None, "sqrt", "best"), "DT": _tree("squared_error", None, "sqrt", "best"),
        "ADA": _ada(0.12, 100, "exponential"), "ANN": _mlp(300, 150, 0, 24, 0, "relu", 0.0005)},
    ("j2.0_over2", "pca2"): {"LGBM": _lgbm(0.5, 5, 50, 0.0001, 0.001, 0.4), "XGB": _xgb(0.004, 5, 400, 0, 0.001, 0.7),
        "CAT": _cat(0.16, 11, 50, 0.01, 0.4), "GB": _gb("friedman_mse", 0.1, "exponential", 3, "sqrt", 50),
        "RF": _rf("gini", 7, "sqrt", 400), "ET": _tree("gini", None, "sqrt", "random"),
        "DT": _tree("gini", None, "sqrt", "random"), "ADA": _ada(0.6, 200),
        "ANN": _mlp(200, 200, 0, 16, 0.0001, "tanh")},
    ("log_decay", "pca2"): {"LGBM": _lgbm(0.006, 5, 200, 0.01, 0.01, 0.4),
        "XGB": _xgb(0.02, 5, 200, 0.01, 0.001, 0.4), "CAT": _cat(None, 9, None, 0.001, 1),
        "GB": _gb(None, 0.01, "absolute_error", 5, "sqrt", 100), "RF": _rf("absolute_error", 5, "sqrt", 50),
        "ET": _tree("squared_error", 5, "sqrt", "random"), "DT": _tree("squared_error", 5, "sqrt", "random"),
        "ADA": _ada(0.06, 100, "square"), "ANN": _mlp(500, 350, 0.1, 16, 0, "relu", 0.005)},
    ("decay_under10", "pca2"): {"LGBM": _lgbm(0.001, 5, 50, 0, 0, 0.4), "XGB": _xgb(0.001, 5, 100, 0, 0, 0.4),
        "CAT": _cat(0.001, 5, 50, 0, 0.55), "GB": _gb("friedman_mse", 0.001, "log_loss", 3, "sqrt", 50),
        "RF": _rf("gini", 3, "sqrt", 200), "ET": _tree("gini", 6, "sqrt", "random"),
        "DT": _tree("gini", 6, "sqrt", "random"), "ADA": _ada(0.04, 50),
        "ANN": _mlp(800, 600, 0.5, 32, 0.0001, "sigmoid")},
    ("decay_under50", "pca2"): {"LGBM": _lgbm(1, 5, 400, 0, 0, 0.4), "XGB": _xgb(0.002, 5, 200, 0.01, 0, 0.4),
        "CAT": _cat(0.002, 9, 200, 0.01, 0.5), "RF": _rf("entropy", 3, "sqrt", 50),
        "ET": _tree("gini", None, "sqrt", "random"), "DT": _tree("gini", None, "sqrt", "random"),
        "ADA": _ada(0.02, 800), "ANN": _mlp(800, 500, 0.5, 32, 0.001, "sigmoid")},
    ("decay_under100", "pca2"): {"LGBM": _lgbm(0.02, 5, 400, 0, 0, 0.4), "XGB": _xgb(0.4, 9, 100, 0.001, 0, 0.6),
        "CAT": _cat(0.5, 9, 200, 0, 0.6), "GB": _gb(None, 1, "log_loss", 16, "sqrt", 400),
        "RF": _rf("gini", 3, "sqrt", 50), "ET": _tree("gini", 9, "sqrt", "random"),
        "DT": _tree("gini", 9, "sqrt", "random"), "ADA": _ada(0.2, 400),
        "ANN": _mlp(800, 600, 0.5, 32, 0.001, "softsign")},
    # ---- pca3
    ("j1.5", "pca3"): {"LGBM": _lgbm(0.06, 7, 400, 0.01, 0.01, 0.4), "XGB": _xgb(0.05, 7, 100, 1e-05, 0.01, 0.45),
        "CAT": _cat(None, 5, None, 0.0001, 0.4), "GB": _gb(None, 0.006, "squared_error", 16, "sqrt", 200),
        "RF": _rf("absolute_error", None, 1.0, 400), "ET": _tree("squared_error", 9, "sqrt", "best"),
        "DT": _tree("squared_error", 9, "sqrt", "best"), "ADA": _ada(0.004, 50, "exponential"),
        "ANN": _mlp(600, 250, 0, 24, 0.001, "relu", 0.0005)},
    ("j1.6", "pca3"): {"LGBM": _lgbm(0.12, -1, 200, 0.001, 0.01, 0.4), "XGB": _xgb(0.01, 13, 200, 1e-05, 0.001, 0.45),
        "CAT": _cat(None, 5, None, 0.01, 0.4), "GB": _gb("friedman_mse", 0.04, "absolute_error", 13, 1.0, 400),
        "RF": _rf("absolute_error", None, "sqrt", 400), "ET": _tree("squared_error", 11, "sqrt", "best"),
        "DT": _tree("squared_error", 11, "sqrt", "best"), "ADA": _ada(0.5, 50, "linear"),
        "ANN": _mlp(300, 450, 0, 16, 0, "relu", 0.001)},
    ("j1.7", "pca3"): {"XGB": _xgb(0.04, 9, 100, 0.001, 0, 0.4), "CAT": _cat(None, 5, None, 0.0001, 0.4),
        "GB": _gb("friedman_mse", 0.16, "squared_error", 5, "sqrt", 50),
        "RF": _rf("absolute_error", None, "sqrt", 400), "ET": _tree("squared_error", 5, 1.0, "best"),
        "DT": _tree("squared_error", 5, 1.0, "best"), "ADA": _ada(0.06, 100, "square"),
        "ANN": _mlp(600, 350, 0, 16, 0.0001, "relu", 0.02)},
    ("j1.8", "pca3"): {"LGBM": _lgbm(0.06, 5, 400, 0.01, 0.001, 0.4), "XGB": _xgb(0.02, 5, 200, 1e-05, 0.01, 0.6),
        "CAT": _cat(None, 5, None, 0.01, 0.4), "GB": _gb("friedman_mse", 0.16, "huber", 3, 1.0, 100),
        "RF": _rf("absolute_error", None, "sqrt", 50), "ET": _tree("squared_error", 9, 1.0, "best"),
        "DT": _tree("squared_error", 9, 1.0, "best"), "ADA": _ada(0.02, 100, "square"),
        "ANN": _mlp(300, 450, 0, 16, 0, "relu", 0.00075)},
    ("j1.9", "pca3"): {"LGBM": _lgbm(0.4, 7, 100, 0.01, 0.01, 0.4), "XGB": _xgb(0.01, 5, 400, 0.001, 0.01, 0.7),
        "CAT": _cat(None, 5, None, 0.01, 0.4), "GB": _gb("friedman_mse", 0.05, "squared_error", 5, 1.0, 200),
        "RF": _rf("absolute_error", 11, "sqrt", 200), "ET": _tree("squared_error", None, 1.0, "random"),
        "DT": _tree("squared_error", None, 1.0, "random"), "ADA": _ada(0.5, 50, "linear"),
        "ANN": _mlp(500, 350, 0, 24, 0.001, "relu", 0.00075)},
    ("j2.0", "pca3"): {"XGB": _xgb(0.008, 9, 400, 0.01, 0.01, 0.4), "CAT": _cat(None, 5, None, 0.01, 0.4),
        "GB": _gb(None, 0.004, "huber", 13, "sqrt", 400), "RF": _rf("absolute_error", 11, "sqrt", 50),
        "ET": _tree("squared_error", None, 1.0, "random"), "DT": _tree("squared_error", None, 1.0, "random"),
        "ADA": _ada(0.2, 50, "square"), "ANN": _mlp(200, 750, 0, 16, 0.001, "relu", 0.01)},
    ("j2.0_over2", "pca3"): {"LGBM": _lgbm(0.5, 7, 50, 0.01, 0.01, 0.4), "CAT": _cat(0.16, 7, 200, 0.01, 0.4),
        "GB": _gb(None, 0.18, "log_loss", 9, "sqrt", 200), "RF": _rf("gini", 11, "sqrt", 200),
        "ET": _tree("entropy", None, "sqrt", "best"), "DT": _tree("entropy", None, "sqrt", "best"),
        "ADA": _ada(0.18, 800), "ANN": _mlp(800, 400, 0.5, 8, 0.0001, "relu")},
    ("log_decay", "pca3"): {"LGBM": _lgbm(0.14, 5, 50, 0.01, 0.01, 0.4), "XGB": _xgb(0.12, 9, 200, 0.01, 0.01, 0.4),
        "CAT": _cat(None, 11, None, 0.001, 1), "GB": _gb("squared_error", 0.06, "quantile", 11, "sqrt", 400),
        "RF": _rf("squared_error", 11, "sqrt", 100), "ET": _tree("squared_error", 5, "sqrt", "random"),
        "DT": _tree("squared_error", 5, "sqrt", "random"), "ADA": _ada(0.8, 50, "exponential"),
        "ANN": _mlp(500, 450, 0, 32, 0.01, "relu", 0.005)},
    ("decay_under10", "pca3"): {"LGBM": _lgbm(0.001, 5, 50, 0, 0, 0.4), "XGB": _xgb(0.14, 7, 100, 0.01, 0.01, 0.4),
        "CAT": _cat(0.001, 5, 50, 0, 0.5), "GB": _gb("friedman_mse", 0.001, "log_loss", 3, "sqrt", 50),
        "RF": _rf("gini", 9, "sqrt", 50), "ET": _tree("gini", 7, "sqrt", "random"), "ADA": _ada(0.004, 800),
        "ANN": _mlp(400, 400, 0, 16, 0.001, "sigmoid")},
    ("decay_under50", "pca3"): {"LGBM": _lgbm(0.6, 5, 50, 0, 0, 0.4), "XGB": _xgb(0.5, 7, 100, 0.0001, 0.01, 0.55),
        "CAT": _cat(0.4, 5, 400, 0.0001, 0.8), "RF": _rf("gini", 3, "sqrt", 100),
        "ET": _tree("gini", 5, "sqrt", "best"), "DT": _tree("gini", 5, "sqrt", "best"), "ADA": _ada(0.12, 50),
        "ANN": _mlp(800, 400, 0.5, 32, 0.001, "softsign")},
    ("decay_under100", "pca3"): {"LGBM": _lgbm(0.6, 5, 400, 0, 0, 0.4), "XGB": _xgb(0.2, 11, 100, 0.0001, 0.01, 0.55),
        "CAT": _cat(0.008, 5, 200, 0.01, 0.5), "GB": _gb(None, 0.15, "exponential", 11, "sqrt", 200),
        "RF": _rf("gini", 5, "sqrt", 100), "ET": _tree("entropy", 5, "sqrt", "best"),
        "DT": _tree("entropy", 5, "sqrt", "best"), "ADA": _ada(0.12, 50),
        "ANN": _mlp(800, 600, 0.5, 32, 0.001, "relu")},
    # ---- tsne2
    ("j1.5", "tsne2"): {"LGBM": _lgbm(0.4, 13, 100, 0.01, 0.001, 0.4), "XGB": _xgb(0.06, 7, 100, 0.001, 0.01, 0.55),
        "CAT": _cat(None, 5, None, 0.01, 0.5), "GB": _gb(None, 0.05, "squared_error", 13, "sqrt", 50),
        "RF": _rf("absolute_error", None, "sqrt", 400), "ET": _tree("absolute_error", 10, 1.0, "random"),
        "DT": _tree("absolute_error", 10, 1.0, "random"), "ADA": _ada(0.008, 100, "linear"),
        "ANN": _mlp(700, 150, 0, 16, 0.0001, "relu", 0.0005)},
    ("j1.6", "tsne2"): {"LGBM": _lgbm(0.2, 11, 50, 0.001, 0.01, 0.4), "XGB": _xgb(0.005, 13, 400, 0.001, 0.0001, 0.4),
        "CAT": _cat(None, 5, None, 0.01, 0.4), "GB": _gb("friedman_mse", 0.12, "absolute_error", 7, "sqrt", 200),
        "RF": _rf("absolute_error", 11, "sqrt", 400), "ET": _tree("squared_error", 9, "sqrt", "random"),
        "DT": _tree("squared_error", 9, "sqrt", "random"), "ADA": _ada(0.02, 400, "exponential"),
        "ANN": _mlp(700, 450, 0, 32, 0, "relu", 0.00075)},
    ("j1.7", "tsne2"): {"LGBM": _lgbm(0.02, -1, 400, 0.001, 0.01, 0.4), "XGB": _xgb(0.006, 13, 400, 0.001, 0, 0.45),
        "CAT": _cat(None, 5, None, 0.001, 0.4), "GB": _gb(None, 0.008, "huber", 13, "sqrt", 200),
        "RF": _rf("absolute_error", None, "sqrt", 50), "ET": _tree("squared_error", 8, 1.0, "random"),
        "DT": _tree("squared_error", 8, 1.0, "random"), "ADA": _ada(0.001, 50, "square"),
        "ANN": _mlp(900, 750, 0, 24, 0.0001, "relu", 0.001)},
    ("j1.8", "tsne2"): {"LGBM": _lgbm(0.18, 9, 50, 0.0001, 0.001, 0.4), "XGB": _xgb(0.04, 9, 100, 0.01, 0, 0.85),
        "CAT": _cat(None, 5, None, 0.001, 0.4), "GB": _gb("squared_error", 0.04, "huber", 7, 1.0, 200),
        "RF": _rf("absolute_error", 11, "sqrt", 50), "ET": _tree("squared_error", 10, 1.0, "random"),
        "DT": _tree("squared_error", 10, 1.0, "random"), "ADA": _ada(0.08, 50, "linear"),
        "ANN": _mlp(900, 150, 0, 24, 0, "relu", 0.001)},
    ("j1.9", "tsne2"): {"LGBM": _lgbm(0.15, 13, 50, 0.01, 0.01, 0.4), "XGB": _xgb(0.05, 5, 100, 0, 0.0001, 0.65),
        "CAT": _cat(None, 5, None, 0.001, 0.4), "GB": _gb(None, 0.005, "squared_error", 9, "sqrt", 400),
        "RF": _rf("absolute_error", 11, "sqrt", 100), "ET": _tree("squared_error", 5, 1.0, "best"),
        "DT": _tree("squared_error", 5, 1.0, "best"), "ADA": _ada(0.15, 50, "square"),
        "ANN": _mlp(900, 150, 0, 24, 0.0001, "relu", 0.0005)},
    ("j2.0", "tsne2"): {"LGBM": _lgbm(0.04, -1, 400, 0.001, 0.01, 0.4), "XGB": _xgb(0.006, 13, 400, 0.01, 0.01, 0.4),
        "CAT": _cat(None, 5, None, 0.0001, 0.4), "GB": _gb(None, 0.008, "squared_error", 13, "sqrt", 200),
        "RF": _rf("absolute_error", None, "sqrt", 400), "ET": _tree("squared_error", 9, "sqrt", "random"),
        "DT": _tree("squared_error", 9, "sqrt", "random"), "ADA": _ada(1, 50, "linear"),
        "ANN": _mlp(600, 150, 0, 24, 0, "relu", 0.0005)},
    ("j2.0_over2", "tsne2"): {"LGBM": _lgbm(0.16, 5, 200, 0, 0.001, 0.4), "XGB": _xgb(0.08, 9, 100, 0.0001, 0, 0.5),
        "CAT": _cat(0.008, 9, 400, 1e-05, 0.95), "GB": _gb("squared_error", 0.6, "log_loss", 5, "sqrt", 50),
        "RF": _rf("gini", 9, "sqrt", 100), "ET": _tree("gini", 8, "sqrt", "best"),
        "DT": _tree("gini", 8, "sqrt", "best"), "ADA": _ada(0.8, 800), "ANN": _mlp(600, 400, 0.5, 8, 0, "relu")},
    ("log_decay", "tsne2"): {"LGBM": _lgbm(0.15, 5, 100, 0.001, 0.01, 0.4),
        "XGB": _xgb(0.18, 5, 100, 0.01, 0.001, 0.5), "GB": _gb(None, 0.18, "squared_error", 3, "sqrt", 50),
        "RF": _rf("squared_error", 9, "sqrt", 50), "ET": _tree("squared_error", 5, "sqrt", "random"),
        "DT": _tree("squared_error", 5, "sqrt", "random"), "ADA": _ada(0.6, 50, "exponential"),
        "ANN": _mlp(700, 550, 0.1, 24, 0.0001, "relu", 0.001)},
    ("decay_under10", "tsne2"): {"LGBM": _lgbm(0.001, 5, 50, 0, 0, 0.4), "XGB": _xgb(0.06, 5, 400, 0.001, 0.01, 0.4),
        "CAT": _cat(0.5, 5, 400, 1e-05, 0.55), "GB": _gb(None, 0.5, "log_loss", 13, "sqrt", 200),
        "RF": _rf("gini", 3, "sqrt", 50), "ET": _tree("gini", 5, "sqrt", "random"),
        "DT": _tree("gini", 5, "sqrt", "random"), "ADA": _ada(0.05, 200),
        "ANN": _mlp(800, 300, 0.5, 32, 0.001, "softsign")},
    ("decay_under50", "tsne2"): {"LGBM": _lgbm(0.6, 5, 400, 0, 0, 0.4), "XGB": _xgb(0.15, 5, 100, 0.001, 0.01, 0.65),
        "GB": _gb(None, 0.5, "log_loss", 3, "sqrt", 50), "RF": _rf("gini", 3, "sqrt", 200),
        "ET": _tree("gini", 6, "sqrt", "random"), "DT": _tree("gini", 6, "sqrt", "random"), "ADA": _ada(0.004, 800),
        "ANN": _mlp(800, 700, 0.5, 32, 0.001, "sigmoid")},
    ("decay_under100", "tsne2"): {"LGBM": _lgbm(1, 5, 400, 0, 0, 0.4), "XGB": _xgb(0.04, 5, 400, 0.001, 0.01, 0.5),
        "CAT": _cat(0.2, 9, 200, 0, 0.75), "GB": _gb(None, 0.1, "exponential", 3, "sqrt", 200),
        "RF": _rf("gini", 3, "sqrt", 200), "ET": _tree("gini", 6, "sqrt", "random"),
        "DT": _tree("gini", 6, "sqrt", "random"), "ADA": _ada(0.12, 50),
        "ANN": _mlp(800, 700, 0.5, 32, 0.001, "softsign")},
    # ---- tsne3
    ("j1.5", "tsne3"): {"LGBM": _lgbm(0.2, 11, 50, 0.001, 0.0001, 0.4), "XGB": _xgb(0.08, 13, 200, 0.01, 0, 0.65),
        "CAT": _cat(None, 5, None, 0.01, 0.45), "GB": _gb("squared_error", 0.05, "absolute_error", 16, "sqrt", 400),
        "RF": _rf("absolute_error", None, "sqrt", 400), "ET": _tree("squared_error", 5, 1.0, "random"),
        "DT": _tree("squared_error", 5, 1.0, "random"), "ADA": _ada(0.02, 100, "linear"),
        "ANN": _mlp(200, 750, 0, 16, 0.0001, "relu", 0.0075)},
    ("j1.6", "tsne3"): {"LGBM": _lgbm(0.01, 13, 400, 0.001, 0.01, 0.4), "XGB": _xgb(0.005, 13, 400, 0.001, 0.01, 0.5),
        "CAT": _cat(None, 5, None, 0.0001, 0.4), "GB": _gb("friedman_mse", 0.01, "absolute_error", 16, "sqrt", 400),
        "RF": _rf("absolute_error", None, 1.0, 400), "ET": _tree("squared_error", 5, 1.0, "random"),
        "DT": _tree("squared_error", 5, 1.0, "random"), "ADA": _ada(0.14, 50, "exponential"),
        "ANN": _mlp(200, 750, 0, 24, 0, "relu", 0.005)},
    ("j1.7", "tsne3"): {"LGBM": _lgbm(0.18, 13, 50, 1e-05, 0.0001, 0.4), "XGB": _xgb(0.006, 13, 400, 0.01, 0.01, 0.6),
        "CAT": _cat(None, 13, None, 0.001, 0.9), "GB": _gb("friedman_mse", 0.04, "absolute_error", 16, "sqrt", 200),
        "RF": _rf("absolute_error", None, 1.0, 400), "ET": _tree("absolute_error", 5, 1.0, "best"),
        "DT": _tree("absolute_error", 5, 1.0, "best"), "ADA": _ada(0.04, 50, "square"),
        "ANN": _mlp(500, 250, 0, 16, 0, "relu", 0.00075)},
    ("j1.8", "tsne3"): {"LGBM": _lgbm(0.08, 9, 50, 0.0001, 0.01, 0.4),
        "XGB": _xgb(0.006, 13, 400, 0.0001, 0.01, 0.55), "CAT": _cat(None, 13, None, 0, 0.65),
        "GB": _gb(None, 0.01, "squared_error", 16, "sqrt", 400), "RF": _rf("absolute_error", None, 1.0, 400),
        "ET": _tree("absolute_error", 6, 1.0, "random"), "DT": _tree("absolute_error", 6, 1.0, "random"),
        "ADA": _ada(0.05, 100, "exponential"), "ANN": _mlp(900, 450, 0, 24, 0.0001, "relu")},
    ("j1.9", "tsne3"): {"LGBM": _lgbm(0.12, 9, 50, 0.01, 0.01, 0.4), "XGB": _xgb(0.06, 11, 100, 0.0001, 0.01, 0.6),
        "CAT": _cat(None, 5, None, 0.001, 0.55), "GB": _gb(None, 0.02, "huber", 16, "sqrt", 400),
        "RF": _rf("absolute_error", None, "sqrt", 400), "ET": _tree("squared_error", 7, 1.0, "random"),
        "DT": _tree("squared_error", 7, 1.0, "random"), "ADA": _ada(0.18, 100, "linear"),
        "ANN": _mlp(200, 150, 0, 16, 0.0001, "relu", 0.0005)},
    ("j2.0", "tsne3"): {"LGBM": _lgbm(0.04, 13, 100, 0.01, 0.001, 0.4), "XGB": _xgb(0.01, 13, 400, 1e-05, 0, 0.55),
        "CAT": _cat(None, 5, None, 0.0001, 0.4), "GB": _gb(None, 0.04, "huber", 16, "sqrt", 100),
        "RF": _rf("absolute_error", None, 1.0, 200), "ET": _tree("squared_error", 6, 1.0, "random"),
        "DT": _tree("squared_error", 6, 1.0, "random"), "ADA": _ada(0.15, 50, "linear"),
        "ANN": _mlp(800, 750, 0, 32, 0.0001, "relu", 0.0025)},
    ("j2.0_over2", "tsne3"): {"LGBM": _lgbm(0.1, 7, 100, 0.001, 0.01, 0.4),
        "XGB": _xgb(0.1, 11, 100, 1e-05, 0.001, 0.5), "CAT": _cat(0.02, 11, 200, 0.0001, 0.85),
        "GB": _gb("friedman_mse", 0.6, "exponential", 7, "sqrt", 400), "RF": _rf("entropy", None, "sqrt", 100),
        "ET": _tree("gini", None, "sqrt", "best"), "DT": _tree("gini", None, "sqrt", "best"), "ADA": _ada(0.1, 100),
        "ANN": _mlp(600, 600, 0, 16, 0, "relu")},
    ("log_decay", "tsne3"): {"LGBM": _lgbm(0.01, 5, 50, 0, 0, 0.4), "XGB": _xgb(0.01, 5, 200, 0.01, 0.01, 0.4),
        "CAT": _cat(None, 13, None, 1e-05, 0.65), "GB": _gb("friedman_mse", 0.002, "huber", 9, 1.0, 200),
        "RF": _rf("absolute_error", 9, "sqrt", 50), "ET": _tree("absolute_error", 5, 1.0, "random"),
        "DT": _tree("absolute_error", 5, 1.0, "random"), "ADA": _ada(0.05, 50, "exponential"),
        "ANN": _mlp(600, 350, 0.2, 24, 0, "relu", 0.0005)},
    ("decay_under10", "tsne3"): {"LGBM": _lgbm(0.001, 5, 50, 0, 0, 0.4), "XGB": _xgb(0.4, 5, 100, 0, 0, 0.7),
        "CAT": _cat(0.5, 7, 200, 0.0001, 0.65), "GB": _gb(None, 0.5, "log_loss", 11, "sqrt", 200),
        "RF": _rf("entropy", 3, "sqrt", 100), "ET": _tree("gini", 5, "sqrt", "random"),
        "DT": _tree("gini", 5, "sqrt", "random"), "ADA": _ada(0.001, 50),
        "ANN": _mlp(800, 500, 0.5, 16, 0.0001, "relu")},
    ("decay_under50", "tsne3"): {"LGBM": _lgbm(1, 5, 400, 0.001, 0, 0.4), "XGB": _xgb(0.8, 11, 100, 0.01, 0.01, 0.4),
        "CAT": _cat(0.2, 5, 100, 0.001, 0.65), "GB": _gb("squared_error", 0.002, "log_loss", 9, "sqrt", 50),
        "RF": _rf("gini", 3, "sqrt", 50), "ET": _tree("entropy", 10, "sqrt", "best"),
        "DT": _tree("entropy", 10, "sqrt", "best"), "ADA": _ada(0.005, 800),
        "ANN": _mlp(800, 700, 0.5, 32, 0.001, "relu")},
    ("decay_under100", "tsne3"): {"LGBM": _lgbm(1, 5, 50, 0.01, 0.01, 0.4), "XGB": _xgb(0.2, 11, 100, 0, 0.01, 0.45),
        "CAT": _cat(0.08, 9, 50, 0, 0.55), "GB": _gb("friedman_mse", 0.006, "log_loss", 9, "sqrt", 200),
        "RF": _rf("gini", 5, "sqrt", 200), "ET": _tree("gini", None, "sqrt", "random"),
        "DT": _tree("gini", None, "sqrt", "random"), "ADA": _ada(0.008, 200),
        "ANN": _mlp(800, 600, 0.5, 32, 0.001, "softsign")},
}

# ---------------------------------------------------------------- interpretation stages of the study
# Models behind each interpretation stage (paper profile). Weighted stages combine all algorithms with
# weights max(score, 0); interaction plots, surrogate trees and TBRFA use one model per task.
STAGE_MODELS = {
    "core_features": {"feature_set": "full", "algorithms": ALGORITHMS},     # weighted importance -> SELECTED
    "h_matrix": {"feature_set": "selected", "algorithms": ALGORITHMS},      # weighted Friedman H matrices
    "interaction_plots": {"feature_set": "selected", "algorithm": {          # 2-D PDP / SHAP of INTERACTION_PAIRS
        "j1.5": "CAT", "j1.6": "GB", "j1.7": "XGB", "j1.8": "RF", "j1.9": "CAT", "j2.0": "RF",
        "j2.0_over2": "RF", "log_decay": "XGB", "decay_under10": "RF", "decay_under50": "CAT",
        "decay_under100": "ADA"}},
    "surrogate_tree": {"feature_set": "selected", "algorithm": {"j2.0_over2": "RF", "decay_under50": "CAT"}},
    "tbrfa": {"feature_set": "selected", "algorithm": {t: "RF" for t in TASKS}},
}

# ---------------------------------------------------------------- ANN (PyTorch MLP, see ann.py)
# hidden_layers hidden layers of `neurons` units, dropout after each, N(0, init_std) weights, L2 on weights.
# Regression: ReLU, Adam(lr), MSE on the standardised target. Classification: activation from the
# grid, RMSprop(lr, default 1e-3), binary cross-entropy. Early stopping on an inner validation fraction.
ANN = {"hidden_layers": 2, "init_std": 0.05, "patience": 20, "validation_fraction": 0.2}

# ---------------------------------------------------------------- interpretation
INTERPRET = {
    "pdp_grid": 100, "pdp_percentiles": (0.0, 1.0),
    "h_rows": 100,                                   # rows sampled for Friedman H (cost ~ rows^2)
    "permutation_repeats": 10,                       # shuffles per column for permutation importance
    "shap_background": 100,                          # background rows for permutation SHAP
    "surrogate_grid": {"max_depth": [3, 4, 5, 6, 7, 8], "splitter": ["best", "random"],
                       "max_features": [None, "sqrt", "log2"]},
    "surrogate_criterion_clf": ["gini", "entropy"],
    "tbrfa_edge_min": 0.5,                           # keep network edges with normalised rho >= this
}
_PAIRS = [("ir_wt", "ru_wt"), ("anode_loading", "ic_anode"), ("cathode_loading", "ic_cathode"),
          ("membrane_thickness", "ew")]
INTERACTION_PAIRS = {"current_density": _PAIRS, "durability": _PAIRS + [("stab_time", "stab_j_max")]}

# ---------------------------------------------------------------- mining
# Qualified: current density > bar (A cm-2) or decay rate < bar (uV h-1).
QUALIFIED_BARS = {"j1.6": [0.5, 0.75, 1.0, 1.25], "j1.8": [0.75, 1.0, 1.25, 1.5, 1.75],
                  "j2.0": [1, 2, 3, 4], "decay_rate": [10, 50, 100]}
# Labels of the 2-D / 3-D maps: j2.0 > 2 A cm-2; decay-rate class 0/1/2/3 split at 10 / 50 / 100 uV h-1.
EMBED_LABELS = {"current_density": {"column": "j2.0", "above": 2.0},
                "durability": {"column": "decay_rate", "bins": [10, 50, 100]}}
APRIORI = {"min_support": 0.03, "min_confidence": 0.2, "max_len": 2}
APRIORI_FEATURES = {
    "current_density": ["temperature", "pressure", "flow_rate", "active_area", "ir_wt", "ru_wt", "o_wt",
                        "ic_anode", "pt_wt", "ic_cathode", "anode_loading", "cathode_loading",
                        "membrane_thickness", "ew"],
}
APRIORI_FEATURES["durability"] = APRIORI_FEATURES["current_density"] + ["stab_j_max", "stab_time"]
# Right-closed bins (lo, hi]; values listed in "points" get their own item (e.g. Ru-free, pure Ir).
BINS = {
    "temperature": {"edges": [30, 40, 50, 60, 70, 80, 90, 100]},
    "pressure": {"edges": [1, 2, 3], "points": [1]},
    "flow_rate": {"edges": [3, 6, 24]},
    "active_area": {"edges": [5, 25]},
    "ir_wt": {"edges": [25, 50, 75, 85], "points": [0, 100]},
    "ru_wt": {"edges": [25, 50, 75], "points": [0]},
    "o_wt": {"edges": [15, 25], "points": [0]},
    "ic_anode": {"edges": [0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.5], "points": [0]},
    "pt_wt": {"edges": [20, 40, 60], "points": [0, 100]},
    "ic_cathode": {"edges": [0.3, 0.4, 0.5, 0.7, 1, 2], "points": [0]},
    "anode_loading": {"edges": [0.25, 0.5, 0.75, 1, 1.5]},
    "cathode_loading": {"edges": [0.25, 0.5]},
    "membrane_thickness": {"edges": [25, 50, 125, 175]},
    "ew": {"edges": [900, 1000, 1100]},
    "stab_j_max": {"edges": [1, 4]},
    "stab_time": {"edges": [100, 500, 2500]},
}
