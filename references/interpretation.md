# Black-box interpretation

Code: `interpret.py`. Settings: `config.INTERPRET`, `config.INTERACTION_PAIRS`, `config.STAGE_MODELS`. Extra for SHAP: `pip install -e '.[interpret]'`. Every function takes a `FittedModel` and works on its training rows, in table units after imputation.

## Feature importance

| call | definition |
|---|---|
| `importance(m, "builtin")` | `feature_importances_`: XGBoost gain, LightGBM split count, CatBoost PredictionValuesChange, impurity decrease for scikit-learn trees. Models without it (ANN) use permutation importance. |
| `importance(m, "permutation")` | drop in R² (regression) or ROC AUC (classification) on the training rows when one column is shuffled (`config.INTERPRET["permutation_repeats"] = 10` repeats) |
| `shap_values(m)` | `(Explanation, importance)`. TreeSHAP for tree models, permutation SHAP otherwise; classification refers to the positive class. Importance = mean abs SHAP. |

- **Normalisation.** Every importance vector sums to 100, so a value reads as "% of the total".
- **PCA / t-SNE models.** Importances refer to the components (`pc1`, `tsne1`, …).
- **Plots.** Use the Explanation with `shap.plots.beeswarm(ex)` for a summary. `shap.plots.scatter(ex[:, "ir_wt"], color=ex[:, "ru_wt"])` gives the 2-D SHAP interaction view of a pair.

## Combining algorithms

The study ranks descriptors by the importance of all nine algorithms of a task, each weighted by its CV score.

```bash
python -m pemwe_ml importance --task j1.9 --features full --method builtin    # builtin | permutation | shap
```

The JSON holds `weights` (max(CV score, 0) per algorithm), `weighted_mean` (score-weighted importance, sum 100), `rank` (score-weighted mean of the per-algorithm ranks, 1 = most important), `per_model` and `skipped`. In Python:

```python
table, fitted = train.benchmark("j1.9", ["full"])
w = interpret.weighted_importance({alg: m for (_, alg), m in fitted.items()}, "shap")   # or "builtin"
w["importance"]      # algorithms x features, each row sums to 100
w["weights"]         # max(CV score, 0): CV R2 or CV ROC AUC
w["weighted_mean"]   # sum(w * importance) / sum(w)
w["rank"]            # per-algorithm rank, 1 = most important
w["weighted_rank"]   # sum(w * rank) / sum(w)
```

- The distribution of `importance × weight` over the nine algorithms gives the violin-plot summary, and `rank` gives the ranking view.
- `interpret.combine(dict_of_frames, weights)` applies the same weighting to any per-model table, for example H matrices.
- With `--profile paper` the nine models use the published settings (`config.PAPER_PARAMS`); `config.STAGE_MODELS["core_features"]` is this stage on the full feature set.

## Feature interactions

- **Friedman H** (`h_statistic(m, features=None, n_rows=100)`): partial dependences are centred and evaluated at the sampled rows. CLI: `explain --method h`.
  - Pairwise (second order): H_jk = sqrt( Σ[PD_jk − PD_j − PD_k]² / Σ PD_jk² ).
  - Total (first order): H_j = sqrt( Σ[f − PD_j − PD_−j]² / Σ f² ).
  - 0 means no interaction. Values above 1 can occur when the joint effect is smaller than the separate effects.
  - Cost ≈ (2p + p(p−1)/2) × rows² predictions; 13 features and 100 rows take a few seconds for tree models.
  - The study averages the H matrices of the nine selected-feature models with the CV weights (`config.STAGE_MODELS["h_matrix"]`; `interpret.combine`).
- **2-D partial dependence** (`pdp2d(m, f1, f2)`, grid of `config.INTERPRET["pdp_grid"] = 100` points per axis over the observed range): average prediction (probability for classifiers) over the training rows. The result is a DataFrame for contour plots. CLI: `explain --method pdp --pair ir_wt ru_wt`.
- **Pairs studied** (`config.INTERACTION_PAIRS[table]`): Ir–Ru content, anode loading–anode I/C, cathode loading–cathode I/C, membrane thickness–EW; durability adds test duration–test current density (`stab_time`–`stab_j_max`). They were chosen from the 78 (13 descriptors) / 105 (15 descriptors) possible pairs by combining the weighted importance with domain knowledge. Each task uses its representative selected-feature model (`config.STAGE_MODELS["interaction_plots"]`).

## Surrogate tree

`surrogate_tree(m)` fits a decision tree to the model's predictions on the training rows. The depth (3–8), split rule, criterion and feature subsampling are chosen by CV (`config.INTERPRET["surrogate_grid"]`).
- It returns the tree, the text rules (`export_text`) and the fidelity (agreement with the model) on train and test rows. CLI: `explain --method surrogate` prints one JSON with `params`, `fidelity_train`, `fidelity_test` and `rules`.
- The study used it on the random-forest `j2.0_over2` and CatBoost `decay_under50` classifiers (`config.STAGE_MODELS["surrogate_tree"]`).

## Random-forest interaction network (TBRFA)

`tbrfa(m)` needs an RF model; the study applied it to the selected-feature RF model of every task.
- **Per feature:** mean minimal depth, number of trees using it, times at the root, impurity importance.
- **Interaction coefficient:** for root variable b and variable a, each tree adds (D − Δd)/D when a splits inside the maximal subtree under the topmost b split. D is the tree depth and Δd the depth of the first a split below b minus one. The sum is divided by the number of trees that use a.
- **Edges:** coefficients are normalised to the maximum, kept if ≥ 0.5 (`config.INTERPRET["tbrfa_edge_min"]`) and merged across directions. Draw them with networkx; node size can follow importance.
- CLI: `explain --method tbrfa` prints one JSON with `importance` (per feature) and `edges` (source, target, weight).

## Design rules reported in the article

- **Importance.** Operating temperature is the most important descriptor at low voltage, and its weight falls as the voltage rises (Arrhenius dependence of the reaction rate). At 2.0 V membrane thickness overtakes it, which points to ohmic losses at high current. Ionomer content and precious-metal loadings gain weight with voltage. Catalyst composition and membrane properties also rank high. For durability, the test current density and duration rank high.
- **Core features.** 13 (current density) / 15 (durability) of the 21 descriptors carry the predictive information: models on the core set perform about as well as on the full set, while PCA and t-SNE maps of the full set carry less.
- **Interactions.** Most pairs interact weakly. Flow rate × chemical-composition pairs score high at 1.5–1.8 V but have no clear physical meaning. Physically meaningful pairs are I/C × loading at 2.0 V and test current density × test duration for durability.
- **Anode catalyst.** About 80 wt.% Ir with Ru as a dopant raises current density; too much Ru turns the SHAP effect negative. For durability, the Ir fraction should be as high as possible (Ir black).
- **Loadings and ionomer.** The anode loading should not exceed 2 mg cm⁻², and SHAP peaks near 1.5 mg cm⁻². The cathode loading is best near 0.2 mg cm⁻². I/C of 0.2–0.25 is best at both electrodes: less ionomer raises the proton-conduction resistance, more fills the electrode pores and raises the oxygen-transport and electron-contact resistance. The decay-rate models show no common loading pattern; the 10 µV h⁻¹ classifier favours a higher loading. An anode loading of 1–1.5 mg cm⁻² balances activity and durability.
- **Membrane.** Thinner membranes and lower EW give higher current density (lower ohmic resistance, higher proton conductivity). Durable MEAs favour membranes above 100 µm.
- **Surrogate trees.** Anode I/C (split near 0.41) is the root of the 2 A cm⁻² random-forest classifier, and EW is the root of the 50 µV h⁻¹ CatBoost classifier.
- **TBRFA.** Minimal-depth importance and the interaction networks agree with the weighted importance and the H matrices.

## Takeaways used downstream

**Current density**
- Kinetic region (1.5–1.7 V): operating temperature dominates. Ohmic region (2.0 V): membrane thickness leads, with ionomer content and loadings close behind.
- Design window: anode ≈ 80 wt.% Ir with some Ru, anode loading ≤ 2 mg cm⁻² (peak near 1.5), cathode ≈ 0.2 mg cm⁻², I/C 0.2–0.25 at both electrodes, thin low-EW membrane.

**Durability**
- Test current density and duration rank high and interact; a decay rate is read together with its test current density and duration.
- Ir-rich anodes (Ir black), membranes above 100 µm and higher loadings (10 µV h⁻¹ classifier) are associated with slower decay.

**Consequences**
- The 13 / 15 core descriptors are `config.SELECTED`, the `selected` feature set behind every later stage (H matrices, interaction plots, surrogate trees, TBRFA; `config.STAGE_MODELS`).
- The studied pairs are `config.INTERACTION_PAIRS`.
- Recommended starting point for new MEA designs: anode loading 1–1.5 mg cm⁻², I/C 0.2–0.25, cathode ≈ 0.2 mg cm⁻²; a 25–50 µm, EW 900–1000 membrane for activity, or above 100 µm with an Ir-black anode for durability. The Apriori rules (`mining.md`) test the same windows without a model.
