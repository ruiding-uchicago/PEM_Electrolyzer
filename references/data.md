# Data

Two tables in `data/`, curated from PEMWE articles published 2006–2021. Load them with `pemwe_ml.data.load(table)`, which renames the database headers (`data.RENAME`) to the canonical names below. `data.task_data(task, feature_set)` returns `(X, y, g)`; `g` holds the values of an optional `groups` column, else None.

| file | rows × columns | content | targets |
|---|---|---|---|
| `current_density.csv` | 578 × 37, 121 articles | MEA design, test conditions and polarisation-curve points | `j1.5` … `j2.0`: current density at 1.5–2.0 V cell voltage (A cm⁻²) |
| `durability.csv` | 87 × 24, 45 articles | MEA design and durability-test conditions | `decay_rate`: (V_end − V_start) / test time, µV h⁻¹ |

## Columns

Abbreviations in brackets are the short labels used in plots and networks. "Header" is the column name of the curated database; any table with either the header or the canonical name loads the same way.

### `current_density.csv` (37 columns)

| canonical | header | meaning | unit / values |
|---|---|---|---|
| `source` | Title | article title | text; kept for reference; not a model feature |
| `country` | Country | country of the authors | text; kept for reference; not a model feature |
| `year` | Year | publication year | 2006–2021; kept for reference; not a model feature |
| `temperature` (OT) | Operating Temperature (℃) | operating temperature | °C |
| `cathode_pressure` | Cathode Pressure (bar) | cathode-side pressure | bar; kept for reference; not a model feature |
| `anode_pressure` | Anode Pressure (bar) | anode-side pressure | bar; kept for reference; not a model feature |
| `pressure` | Operating Pressure (bar) | operating pressure | bar |
| `flow_rate` (FR) | Flow Rate (mL min-1) | water flow rate | mL min⁻¹ |
| `active_area` (AA) | Active Area (cm2) | MEA active area | cm² |
| `ir_wt` (IR), `ru_wt` (RU), `o_wt` (O), `c_wt` | Ir wt. %, Ru wt.%, O wt. %, C wt. % | Ir, Ru, O, C content of the anode catalyst | wt.% |
| `supported` | Pure_0/Supported_1 | anode catalyst type | 0 = unsupported, 1 = supported |
| `anode_catalyst` | Anode Catalyst Type | anode catalyst as named in the article (e.g. `IrO2`, `Ir black`, `IrRuOx`) | text; kept for reference; not a model feature |
| `ic_anode` (ICA) | I/C in Anode | anode ionomer / catalyst mass ratio | – |
| `pt_wt` (PT) | Pt wt. % | Pt content of the cathode catalyst | wt.% |
| `ic_cathode` (ICC) | I/C in Cathode | cathode ionomer / catalyst mass ratio | – |
| `anode_catalyst_loading` | Anode Catalyst Loading | anode loading as written in the article | text; kept for reference; not a model feature |
| `cathode_catalyst_loading` | Catahode Catalyst Loading | cathode loading as written in the article | text; kept for reference; not a model feature |
| `anode_loading` (AL) | Anode Precious Metal Loading (mg cm-2 Ir/Ru/Pt/Pd) | anode precious-metal loading | mg cm⁻² |
| `cathode_loading` (CL) | Cathode Precious Metal Loading (mg cm-2 Pt/Pd) | cathode precious-metal loading | mg cm⁻² |
| `mea_method` | MEA Preparation Method | electrode architecture as text (`CCM` / `GDE`) | text; kept for reference; not a model feature |
| `gde` | CCM_0/GDE_1 | electrode architecture | 0 = catalyst-coated membrane, 1 = gas-diffusion electrode |
| `membrane_thickness` (MT) | Membrane Thickness (μm) | membrane thickness | µm |
| `ew` (EW) | EW | membrane equivalent weight | g mol⁻¹ |
| `membrane` | Type | membrane product or polymer (e.g. `Nafion 115`) | text; kept for reference; not a model feature |
| `j1.5` … `j2.0` | Current at 1.5 V … Current at 2.0 V | current density at 1.5, 1.6, 1.7, 1.8, 1.9, 2.0 V | A cm⁻² (targets) |
| `stab_j_min`, `stab_j_max` (CD) | Minimum / Maximum Stability Current Density (A cm-2) | minimum / maximum current density of the stability operation | A cm⁻² |
| `stab_period` | Fluctuation period (h) | period of a cycled load (0 = constant current) | h |
| `stab_time` (ST) | Stability Test Time (h-1) | duration of the stability operation | h |

### `durability.csv` (24 columns)

`source`, `temperature`, `pressure`, `flow_rate`, `active_area`, `ir_wt`, `ru_wt`, `o_wt`, `c_wt`, `supported`, `anode_catalyst`, `ic_anode`, `pt_wt`, `ic_cathode`, `anode_loading`, `cathode_loading`, `gde`, `membrane_thickness`, `ew`, `stab_j_min`, `stab_j_max`, `stab_period`, `stab_time` with the meanings above (`source` and `anode_catalyst` kept for reference; not model features), plus the target:

| canonical | header | meaning | unit |
|---|---|---|---|
| `decay_rate` | Decay Rate (μV h-1) | average voltage decay rate of the durability test | µV h⁻¹ |

### Notes

- In `durability.csv` the four `stab_*` columns describe the durability test itself. Constant-current tests have `stab_j_min = stab_j_max`.
- In `current_density.csv` they describe the operating history before the polarisation curve was recorded. All four are 0 for a fresh MEA.
- Blank cells are values the article did not report. In `current_density.csv` there are 620 blank descriptor cells in 10 columns (largest: `ic_cathode` 193, `ic_anode` 174, `flow_rate` 112). The models impute them (`references/modeling.md`). `durability.csv` has no blank cells.
- Four durability tests have a negative decay rate: the cell voltage fell during the test. For the log target they are floored at 1 µV h⁻¹ (`config.DECAY_LOG_FLOOR`).

## Tasks (`config.TASKS`)

| task | table | type | target |
|---|---|---|---|
| `j1.5`, `j1.6`, `j1.7`, `j1.8`, `j1.9`, `j2.0` | current_density | regression | j at that voltage (A cm⁻²) |
| `j2.0_over2` | current_density | classification | 1 if j(2.0 V) > 2 A cm⁻² (328 / 578 positive) |
| `log_decay` | durability | regression | log10 of the decay rate (µV h⁻¹) |
| `decay_under10`, `decay_under50`, `decay_under100` | durability | classification | 1 if decay rate < 10 / 50 / 100 µV h⁻¹ (17 / 43 / 54 of 87) |

## Feature sets (`config.FEATURE_SETS`)

| name | inputs |
|---|---|
| `full` | the 21 descriptors of `config.FULL` (every column above except targets and reference columns) |
| `selected` | 13 core descriptors for current density: `temperature, flow_rate, active_area, ir_wt, ru_wt, o_wt, ic_anode, pt_wt, ic_cathode, anode_loading, cathode_loading, membrane_thickness, ew`. Durability adds `stab_j_max, stab_time` (15). |
| `pca2`, `pca3` | first 2 / 3 principal components of the standardised full set |
| `tsne2`, `tsne3` | 2-D / 3-D t-SNE map of the standardised full set |

The core sets are constant lists in `config.SELECTED`, taken from the score-weighted importance of the full-feature models (`references/interpretation.md`). For new data, derive a core set the same way: `python -m pemwe_ml importance --task j1.9 --features full`, or `interpret.weighted_importance` of a full-feature `benchmark`.

## New MEA rows and new tables

- `FittedModel.predict(df)` and `python -m pemwe_ml predict --input file.csv` take any CSV with the column names above; `--input current_density` predicts the shipped table. Missing descriptor columns or blank cells are imputed by the model's fitted imputer.
- Every loader takes `df=` (DataFrame or CSV path) and every CLI command that reads a table takes `--data PATH`, so a table with the same columns (extended or replaced) runs through the whole workflow.
