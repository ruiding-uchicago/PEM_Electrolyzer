"""Load the two tables and build (X, y) for a modelling task.

data/current_density.csv   578 MEA records, 37 columns: 21 descriptors (blank = not reported), j at 1.5-2.0 V (A cm-2)
data/durability.csv         87 durability tests, 24 columns: 21 descriptors, average decay rate (uV h-1)

Column meanings and units: references/data.md. Every loader accepts `df=`: a DataFrame or CSV path with the
same columns (canonical names, or the column headers listed in RENAME) in place of the shipped table.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

_PKG = Path(__file__).resolve().parent
DATA_DIR = _PKG / "data" if (_PKG / "data").is_dir() else _PKG.parent / "data"  # installed | source tree
TABLES = {"current_density": DATA_DIR / "current_density.csv", "durability": DATA_DIR / "durability.csv"}
J_COLUMNS = ["j1.5", "j1.6", "j1.7", "j1.8", "j1.9", "j2.0"]

# Column headers of the curated database -> canonical names (references/data.md).
RENAME = {
    "Title": "source", "Country": "country", "Year": "year",
    "Operating Temperature (℃)": "temperature", "Cathode Pressure (bar)": "cathode_pressure",
    "Anode Pressure (bar)": "anode_pressure", "Operating Pressure (bar)": "pressure",
    "Flow Rate (mL min-1)": "flow_rate", "Active Area (cm2)": "active_area",
    "Ir wt. %": "ir_wt", "Ru wt.%": "ru_wt", "O wt. %": "o_wt", "C wt. %": "c_wt",
    "Pure_0/Supported_1": "supported", "Anode Catalyst Type": "anode_catalyst",
    "I/C in Anode": "ic_anode", "Pt wt. %": "pt_wt", "I/C in Cathode": "ic_cathode",
    "Anode Catalyst Loading": "anode_catalyst_loading", "Catahode Catalyst Loading": "cathode_catalyst_loading",
    "Anode Precious Metal Loading (mg cm-2 Ir/Ru/Pt/Pd)": "anode_loading",
    "Cathode Precious Metal Loading (mg cm-2 Pt/Pd)": "cathode_loading",
    "MEA Preparation Method": "mea_method", "CCM_0/GDE_1": "gde",
    "Membrane Thickness (μm)": "membrane_thickness", "EW": "ew", "Type": "membrane",
    "Current at 1.5 V": "j1.5", "Current at 1.6 V": "j1.6", "Current at 1.7 V": "j1.7",
    "Current at 1.8 V": "j1.8", "Current at 1.9 V": "j1.9", "Current at 2.0 V": "j2.0",
    "Minimum Stability Current Density (A cm-2)": "stab_j_min",
    "Maximum Stability Current Density (A cm-2)": "stab_j_max",
    "Fluctuation period (h)": "stab_period", "Stability Test Time (h-1)": "stab_time",
    "Decay Rate (μV h-1)": "decay_rate",
}
# Columns kept for reference; not model features.
REFERENCE = ["source", "country", "year", "cathode_pressure", "anode_pressure", "anode_catalyst",
             "anode_catalyst_loading", "cathode_catalyst_loading", "mea_method", "membrane"]


def _check(name: str, options, kind: str) -> None:
    if name not in options:
        raise ValueError(f"unknown {kind} {name!r}; choose from {sorted(options)}")


def read(path) -> pd.DataFrame:
    """A CSV table with canonical column names (headers in RENAME are translated)."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""]).rename(columns=RENAME)


def load(table: str = "current_density", df=None) -> pd.DataFrame:
    """One table as a DataFrame (missing values are NaN). df: DataFrame or CSV path to use instead."""
    _check(table, TABLES, "table")
    if df is None:
        return read(TABLES[table])
    if isinstance(df, pd.DataFrame):
        return df.rename(columns=RENAME)
    return read(df)


def features(task_or_table: str, feature_set: str = "full") -> list[str]:
    """Input columns of a feature set ('full' or 'selected'; PCA/t-SNE sets start from 'full')."""
    table = config.TASKS[task_or_table]["table"] if task_or_table in config.TASKS else task_or_table
    _check(table, TABLES, "task or table")
    _check(feature_set, config.FEATURE_SETS, "feature set")
    cols, _, _ = config.FEATURE_SETS[feature_set]
    return list(config.FULL) if cols == "full" else list(config.SELECTED[table])


def target(task: str, df=None) -> pd.Series:
    """Task target: raw j (A cm-2), log10 decay rate, or a 0/1 label."""
    _check(task, config.TASKS, "task")
    t = config.TASKS[task]
    df = load(t["table"], df)
    y = df[t["target"]].astype(float)
    if t.get("transform") == "log10":
        y = np.log10(y.clip(lower=config.DECAY_LOG_FLOOR)).rename(f"log10_{t['target']}")
    if "label" in t:
        op, thr = t["label"]
        y = ((y > thr) if op == ">" else (y < thr)).astype(int).rename(task)
    return y


def task_data(task: str, feature_set: str = "full", groups: str | None = None, df=None):
    """(X, y, g) for one task; g holds the values of column `groups`, or None."""
    _check(task, config.TASKS, "task")
    t = config.TASKS[task]
    df = load(t["table"], df)
    X = df[features(task, feature_set)].astype(float)
    if groups:
        _check(groups, df.columns, "group column")
    g = df[groups].to_numpy() if groups else None
    return X, target(task, df), g


def summary() -> dict:
    """Compact JSON-able overview of the shipped data and tasks."""
    cd, du = load("current_density"), load("durability")
    out = {
        "current_density": {"rows": len(cd), "columns": len(cd.columns), "sources": int(cd["source"].nunique()),
                            "missing_cells": {c: int(n) for c, n in cd[config.FULL].isna().sum().items() if n},
                            "j_mean_A_cm2": cd[J_COLUMNS].mean().round(3).to_dict()},
        "durability": {"rows": len(du), "columns": len(du.columns), "sources": int(du["source"].nunique()),
                       "decay_rate_median_uV_h": float(du["decay_rate"].median())},
        "tasks": {},
        "feature_sets": {k: v[1] or v[0] for k, v in config.FEATURE_SETS.items()},
    }
    for name, t in config.TASKS.items():
        y = target(name)
        out["tasks"][name] = ({"kind": "clf", "positives": int(y.sum()), "rows": len(y)} if t["kind"] == "clf"
                              else {"kind": "reg", "mean": round(float(y.mean()), 3), "std": round(float(y.std()), 3)})
    return out
