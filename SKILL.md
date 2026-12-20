---
name: pemwe-ml
description: Machine-learning workflow for membrane electrode assemblies (MEAs) of proton-exchange-membrane water electrolysers (PEMWEs). It predicts current density at 1.5–2.0 V and durability (voltage decay rate) from 21 MEA design and test descriptors with nine algorithms and six feature strategies. Models are interpreted with importance, SHAP, partial dependence, Friedman H, surrogate trees, random-forest interaction networks and Apriori rules. Use it to query the PEMWE MEA datasets, train or benchmark models (search grids or the published hyper-parameters), predict new MEA designs, derive design rules, or adapt any stage to new data.
license: MIT
---

# pemwe_ml: agent-ready PEMWE MEA modelling

This repository is self-contained and is the preferred starting point: the data tables and the code for every stage are here.

Read this file first. Open a `references/` page only when the task needs it.

## What is here

- `data/`: two tables, ~0.2 MB in total.
  - `current_density.csv`: 578 MEA records × 37 columns from 121 articles → current density at 1.5–2.0 V (A cm⁻²).
  - `durability.csv`: 87 durability tests × 24 columns from 45 articles → average decay rate (µV h⁻¹).
- `pemwe_ml/`: the method as a small package. All settings are in `pemwe_ml/config.py`: tasks, feature sets, search grids, the published hyper-parameters of every task × feature set × algorithm (`PAPER_PARAMS`), the models behind each interpretation stage (`STAGE_MODELS`), ANN, interpretation and mining.

## Setup

```bash
pip install -e .                 # core: pandas, scikit-learn, xgboost, lightgbm, catboost
pip install -e '.[ann]'          # + PyTorch MLP (algorithm ANN)
pip install -e '.[interpret]'    # + SHAP
pip install -e '.[mining]'       # + Apriori (mlxtend)
```

## Fast paths (CLI prints one JSON object or one CSV)

```bash
python -m pemwe_ml info                                                       # tables, tasks, feature sets
python -m pemwe_ml train --task j1.9 --features selected --algorithm GB --out gb19.pkl
python -m pemwe_ml train --task decay_under50 --features selected --algorithm CAT --profile paper --out cat50.pkl
python -m pemwe_ml train --task j2.0_over2 --features selected --algorithm RF --out rf20.pkl
python -m pemwe_ml benchmark --task decay_under50 --features full selected pca2 tsne2
python -m pemwe_ml importance --task j1.9 --features full --method builtin     # score-weighted importance and rank, 9 algorithms
python -m pemwe_ml predict --model gb19.pkl --input current_density           # or a CSV path
python -m pemwe_ml explain --model gb19.pkl --method shap                     # builtin|permutation|shap|h|pdp|surrogate|tbrfa
python -m pemwe_ml explain --model gb19.pkl --method h --rows 50
python -m pemwe_ml explain --model gb19.pkl --method pdp --pair ir_wt ru_wt
python -m pemwe_ml explain --model cat50.pkl --method surrogate
python -m pemwe_ml explain --model rf20.pkl --method tbrfa
python -m pemwe_ml rules --target j1.6 --bar 1.0                              # Apriori rules item -> QUALIFIED
python -m pemwe_ml correlate --table durability --method spearman
```

- `--profile quick` (default) uses small grids (about a minute for nine algorithms); `--profile full` searches the study's grids (the boosted-tree grids need cluster time); `--profile paper` fits the published hyper-parameters directly.
- `--groups COLUMN` makes the row partitions and CV folds follow the values of that column.
- `--data PATH` (train, benchmark, importance, rules, correlate) runs the command on a CSV with the same columns in place of the shipped table.

## Python entry points

```python
from pemwe_ml import config, data, train, interpret, mining
X, y, _ = data.task_data("j1.9", "selected")             # df="my_table.csv" for another table
m = train.fit("j1.9", "selected", "GB")                  # grid search by CV, refit
m.cv, m.test, m.predict(new_df)
p = train.fit("decay_under50", "selected", "CAT", profile="paper")   # published setting, config.PAPER_PARAMS
table, fitted = train.benchmark("j1.9", ["full"])        # 9 algorithms on one feature set
w = interpret.weighted_importance({a: f for (_, a), f in fitted.items()}, "shap")   # weights = max(CV score, 0)
interpret.h_statistic(m); interpret.pdp2d(m, "ir_wt", "ru_wt"); interpret.surrogate_tree(m)
mining.rules("j1.6", 1.0); mining.rule_trend("j1.6")
```

## Where to look

| task | read |
|---|---|
| column meanings, units, blank cells, tasks, feature sets, input format for new MEAs | `references/data.md` |
| fitting, preprocessing, nine algorithms, search grids, published hyper-parameters (`paper` profile), stage models, ANN, metrics, benchmark, adding data / new descriptors | `references/modeling.md` |
| importance, SHAP, weighting across algorithms, Friedman H, 2-D PDP, surrogate tree, TBRFA, design rules and takeaways used downstream | `references/interpretation.md` |
| correlations, PCA/t-SNE maps, Apriori rules and lift trends, database patterns and takeaways used downstream | `references/mining.md` |

## Invariants

- Current density is in A cm⁻². Durability uses the decay rate in µV h⁻¹: regression on its log10, classes at < 10 / 50 / 100.
- Every model is the pipeline `impute → scale → reduce → model`. `predict` passes new rows through the same fitted steps and returns j (A cm⁻²), log10 decay rate or P(label = 1).
- The `stab_*` columns describe the durability test itself in `durability.csv`, and the operating history before the polarisation curve in `current_density.csv` (all 0 for a fresh MEA).
- A blank cell means the article did not report the value; the pipeline imputes it.
- QUALIFIED (Apriori) means current density > bar (A cm⁻²) or decay rate < bar (µV h⁻¹), with the bars of `config.QUALIFIED_BARS`.
- The `selected` feature set is a constant list (`config.SELECTED`). For new data, re-derive it with `importance --features full` (`interpret.weighted_importance`).
