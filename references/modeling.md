# Modelling: 11 tasks × 6 feature sets × 9 algorithms

Code: `train.py` (fitting, benchmark), `features.py` (preprocessing), `models.py` (algorithms, grids, published settings), `ann.py` (PyTorch MLP). Settings: `config.py` (`SCORING`, `IMPUTER`, `TSNE`, `GRIDS`, `GRID_VARIANTS`, `QUICK_GRIDS`, `SEARCH_ITER`, `PAPER_PARAMS`, `STAGE_MODELS`, `ANN`).

## Fitting (`train.fit`)

`train.fit(task, feature_set, algorithm, profile)` builds the pipeline and sets its hyper-parameters:

| profile | hyper-parameters |
|---|---|
| `quick` | 5-fold CV grid search over `config.QUICK_GRIDS` (about one minute for nine algorithms on one task) |
| `full` | 5-fold CV search over the study's grids (`config.GRIDS` + `config.GRID_VARIANTS`); the ANN samples `config.SEARCH_ITER["ANN"] = 60` configurations. The full LightGBM/XGBoost grids have 10⁵–10⁶ points, so plan cluster time or trim them. |
| `paper` | the published setting of that task × feature set × algorithm (`config.PAPER_PARAMS`), scored by the same 5-fold CV |

CV selection metric: R² (regression) or ROC AUC (classification) (`config.SCORING`). `FittedModel` keeps the pipeline, best parameters, CV mean/std, and train and test metrics; `save()` / `FittedModel.load()` store and restore it.

## Pipeline

`impute → scale → reduce → model`. `predict` on new rows runs the same fitted steps.

| step | setting |
|---|---|
| impute | `IterativeImputer` over the input columns. Profiles full / paper (the study's setting): CatBoost (400 trees), initial `most_frequent`, 10 rounds, tol 1e-3. Profile quick: extra-trees (30), 5 rounds. |
| scale | `StandardScaler` for the ANN and before PCA / t-SNE; tree models see raw units. |
| reduce | `PCA(n)`; or `TSNEMap(n)`: t-SNE of the fitted rows (perplexity 30, learning rate 500, random init; profiles full / paper: exact, 10 000 iterations), with new rows placed by distance-weighted 5-NN regression onto the fitted map. |

## Algorithms (`models.py`)

| key | estimator |
|---|---|
| LGBM | LightGBM |
| XGB | XGBoost |
| CAT | CatBoost (Plain boosting) |
| GB | scikit-learn gradient boosting |
| RF | random forest |
| ET | a single extremely randomised tree (`ExtraTreeRegressor/Classifier`) |
| DT | decision tree |
| ADA | AdaBoost |
| ANN | PyTorch MLP, `ann.py` |

- **ANN.**
  - Layers: `config.ANN["hidden_layers"] = 2` hidden layers of `neurons` units with dropout after each; weights N(0, 0.05); L2 penalty `l2` on hidden weights.
  - Regression: ReLU, Adam(`lr`), MSE on the standardised target. Classification: `activation` from the grid, RMSprop(`lr`, 1e-3 by default), binary cross-entropy.
  - Training: early stopping on an inner validation fraction of 20 % (patience 20); the best epoch is restored.

## Search grids and published settings

- **Search space.** `config.GRIDS[kind][algorithm]` are the grids of the selected-feature models; `config.GRID_VARIANTS[(kind, strategy)]` lists the options that differ for the full-feature (`full`) and PCA / t-SNE (`reduced`) models. Together they are the study's search space (SI Tables S3 classification and S4 regression). `models.grid(algorithm, kind, profile, feature_set, task)` returns the grid a search uses.
- **Published settings.** `config.PAPER_PARAMS[(task, feature_set)][algorithm]` holds the optimized hyper-parameters of the study's 594 models (Supporting Information, optimized hyper-parameter combinations). Options that are not listed keep the library default. `models.published(task, feature_set, algorithm)` returns one entry, and `profile="paper"` fits it directly:

```python
m = train.fit("decay_under50", "selected", "CAT", profile="paper")
config.PAPER_PARAMS[("j1.9", "selected")]["GB"]
```

- **Stage models.** `config.STAGE_MODELS` records which models each interpretation stage of the study used: all nine full-feature models for the core-feature selection, all nine selected-feature models for the H matrices, one selected-feature model per task for the interaction plots (e.g. `j1.5` CatBoost, `j1.6` GB, `j2.0` RF, `log_decay` XGBoost, `decay_under100` AdaBoost), RF `j2.0_over2` and CatBoost `decay_under50` for the surrogate trees, and RF for TBRFA.

## Metrics (`train.metrics`)

- **Regression:** R², MAE, MSE, RMSE and Pearson `r`.
- **Classification:** ROC AUC (from predicted probabilities), accuracy, precision, recall, F1.
- **CV values:** mean and standard deviation of each metric over the folds.

## Benchmark (`train.benchmark`)

```python
table, fitted = train.benchmark("j1.7", ["full", "selected", "pca2", "pca3", "tsne2", "tsne3"])
```

- `table` holds the CV, train and test metrics and `best_params` of every feature set and algorithm. It gives the radar-chart comparison of feature strategies and the per-algorithm comparison before and after feature selection.
- `fitted[(feature_set, algorithm)]` are `FittedModel`s, ready for `interpret`.
- A model whose optional package is missing, or that has no published setting under `profile="paper"`, is skipped with a warning; column `skipped` gives the reason. The call raises if no model is fitted.
- CLI: `python -m pemwe_ml benchmark --task j1.7 --features full selected`; add `--out table.csv` for every column.

## Adding data / new descriptors

- **More rows.** Append rows with the same columns (`references/data.md`) and a `source` value per article, then pass the table as `df=` (Python) or `--data PATH` (CLI) to `fit`, `benchmark`, `importance`, `correlate` and `rules`.
- **New descriptors.** Add the column to the table and its name to `config.FULL`; re-derive the core set with `python -m pemwe_ml importance --task j1.9 --features full` and update `config.SELECTED`.
- `log_decay` predictions are log10(µV h⁻¹); use `10 ** pred` for the rate.
- Predicting the whole polarisation curve of a design: fit `j1.5` … `j2.0` and call `predict` on the same rows.
