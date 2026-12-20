# Model-free mining

Code: `mining.py`. Settings: `config.APRIORI`, `APRIORI_FEATURES`, `BINS`, `QUALIFIED_BARS`, `EMBED_LABELS`. Extra for Apriori: `pip install -e '.[mining]'`. Every function takes `df=` (DataFrame or CSV path) and the CLI commands take `--data PATH` for a table with the same columns.

## Correlations

`mining.correlations(table, method)` returns the Pearson, Kendall or Spearman matrix over the 21 descriptors, using pairwise-complete rows. CLI: `python -m pemwe_ml correlate --table durability --method spearman`. In both tables `stab_j_min` and `stab_j_max` correlate strongly (> 0.9 for every method). In `current_density.csv` their rank correlations with `stab_time` also exceed 0.9, because most records are fresh MEAs with all three at 0. Ir and Ru contents anti-correlate (Pearson about −0.7). No other pair exceeds about 0.7 in magnitude.

## 2-D / 3-D maps

`mining.embedding(table, "pca" | "tsne", n_components)` imputes, standardises and embeds all rows for plotting. PCA stores the explained variance in `.attrs`.
- Labels (`config.EMBED_LABELS`): `j2.0 > 2 A cm⁻²` for current density; decay-rate class 0/1/2/3 = < 10 / 10–50 / 50–100 / ≥ 100 µV h⁻¹ for durability.
- These maps are for visual inspection. The PCA/t-SNE feature sets used for modelling are described in `references/modeling.md`.

## Association rules (Apriori)

- **Transactions** (`mining.transactions(target, bar)`): one item list per record. Each descriptor in `config.APRIORI_FEATURES` becomes a binned item such as `25<membrane_thickness<=50`, `ru_wt=0` or `ir_wt=100`. Bins are right-closed, edges in `config.BINS`; blank cells give no item. The record also gets `QUALIFIED` or `NOT_QUALIFIED`.
  - Qualified: current density > bar (A cm⁻²) or decay rate < bar (µV h⁻¹).
  - Bars (`config.QUALIFIED_BARS`): j1.6 0.5/0.75/1/1.25; j1.8 0.75–1.75; j2.0 1–4; decay rate 10/50/100.
- **Rules** (`mining.rules(target, bar)`): Apriori with support ≥ 0.03, confidence ≥ 0.2 and itemsets of length ≤ 2. Rules with consequent `QUALIFIED` are ranked by lift. Columns: support, confidence, lift, count. Lift > 1 means the item raises the chance of a qualified record.
- **Trend** (`mining.rule_trend(target)`): lift and support of every `item → QUALIFIED` rule across the bars. This is the view behind "lift rises as the requirement tightens".

CLI: `python -m pemwe_ml rules --target j1.6 --bar 1.0`.

## Patterns in the database

- Thinner membranes go with higher current density at the same voltage.
- Records without Ir in the anode catalyst have low current density.
- Most tests run at 70–80 °C; the few room-temperature (25 °C) records perform poorly.
- Anode precious-metal loadings are mostly 0.1–1.2 mg cm⁻².
- Most durability tests use a constant current, and the average decay rate tends to fall as the test gets longer.
- A large share of the durability records use Ir-black anodes.
- Most current densities in the table are of the order of A cm⁻².

## Findings reported in the article

- Membranes of 25–50 µm are the most favourable item for high current density at every voltage, and their lift rises as the bar tightens from 0.5 to 1.25 A cm⁻² at 1.6 V.
- Weighing lift and support, EW 900–1000 and anode I/C below 0.2 are favoured for current density.
- Ir-black anodes are favoured for low decay rates.
- These rules agree with the PDP and SHAP results of the models (`interpretation.md`).

## Takeaways used downstream

**Current density**
- Thin membranes (25–50 µm) are the strongest single design item, and their advantage grows with the performance requirement.
- Moderate-EW membranes (900–1000, below the 1100 of standard Nafion) and low anode ionomer content (I/C < 0.2) recur among the qualified records.

**Durability**
- Ir black is the anode item associated with low decay rates.
- The average decay rate depends on test duration and load mode, so `stab_time` and `stab_j_max` enter the durability feature set.

**Consequences**
- The rule items match the model-based design window (`interpretation.md`, Takeaways), so the two methods can be used to cross-check a proposed MEA design.
- `rule_trend` over `config.QUALIFIED_BARS` gives the lift-versus-requirement curves; run it on an extended table (`df=` / `--data`) to see whether a design window still holds.
