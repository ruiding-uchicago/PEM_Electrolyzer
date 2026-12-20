"""Model-free analysis of the tables: correlations, 2-D/3-D maps, Apriori association rules.
Every function takes `df=`: a DataFrame or CSV path in place of the shipped table.

correlations   Pearson / Kendall / Spearman over the 21 descriptors (pairwise-complete rows)
embedding      PCA or t-SNE map of the standardised descriptors, labelled for plotting
transactions   one item list per record: binned descriptors (config.BINS) + QUALIFIED / NOT_QUALIFIED
rules          Apriori rules (support, confidence, lift, count), ranked by lift
rule_trend     lift and support of every "item -> QUALIFIED" rule across several bars
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from . import config, data, features


def _table(target: str) -> str:
    return "durability" if target == "decay_rate" else "current_density"


def correlations(table: str = "current_density", method: str = "pearson", df=None) -> pd.DataFrame:
    """Correlation matrix of the 21 descriptors."""
    return data.load(table, df)[config.FULL].corr(method=method)


def _label(df, table):
    lab = config.EMBED_LABELS[table]
    if "above" in lab:
        return (df[lab["column"]] > lab["above"]).astype(int)
    return np.digitize(df[lab["column"]], lab["bins"])


def embedding(table: str = "current_density", method: str = "pca", n_components: int = 2,
              profile: str = "quick", df=None) -> pd.DataFrame:
    """Components of all rows plus a label (config.EMBED_LABELS): j2.0 > 2 A cm-2 (current density) or
    decay-rate class 0/1/2/3 = <10 / 10-50 / 50-100 / >=100 uV h-1 (durability).
    PCA adds `explained_variance` to attrs."""
    df = data.load(table, df)
    X = features.imputer(profile).fit_transform(df[config.FULL])
    X = StandardScaler().fit_transform(X)
    if method == "pca":
        pca = PCA(n_components=n_components)
        Z = pca.fit_transform(X)
    else:
        Z = TSNE(n_components=n_components, **config.TSNE[profile]).fit_transform(X)
    out = pd.DataFrame(Z, columns=[f"{method}{i + 1}" for i in range(n_components)])
    out["label"] = _label(df, table)
    if method == "pca":
        out.attrs["explained_variance"] = pca.explained_variance_ratio_.tolist()
    return out


def _item(name, v):
    b = config.BINS[name]
    if v in b.get("points", []):
        return f"{name}={v:g}"
    e = b["edges"]
    if v <= e[0]:
        return f"{name}<={e[0]:g}"
    if v > e[-1]:
        return f"{name}>{e[-1]:g}"
    for lo, hi in zip(e, e[1:]):
        if lo < v <= hi:
            return f"{lo:g}<{name}<={hi:g}"


def transactions(target: str = "j1.6", bar: float = 1.0, df=None) -> list[list[str]]:
    """Qualified = current density > bar (A cm-2) or decay rate < bar (uV h-1). Blank cells give no item."""
    table = _table(target)
    df = data.load(table, df)
    good = df[target] < bar if target == "decay_rate" else df[target] > bar
    cols = config.APRIORI_FEATURES[table]
    return [[_item(c, row[c]) for c in cols if pd.notna(row[c])] + ["QUALIFIED" if q else "NOT_QUALIFIED"]
            for (_, row), q in zip(df.iterrows(), good)]


def rules(target: str = "j1.6", bar: float = 1.0, qualified_only: bool = True, df=None,
          **apriori_kw) -> pd.DataFrame:
    """Apriori on the transactions (config.APRIORI). qualified_only keeps rules whose consequent is QUALIFIED."""
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    s = {**config.APRIORI, **apriori_kw}
    T = transactions(target, bar, df)
    te = TransactionEncoder()
    M = pd.DataFrame(te.fit(T).transform(T), columns=te.columns_)
    fi = apriori(M, min_support=s["min_support"], use_colnames=True, max_len=s["max_len"])
    r = association_rules(fi, num_itemsets=len(T), metric="confidence", min_threshold=s["min_confidence"])
    r = r[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
    r["count"] = (r["support"] * len(T)).round().astype(int)
    if qualified_only:
        r = r[r["consequents"] == frozenset({"QUALIFIED"})]
    r["antecedents"] = r["antecedents"].map(lambda s: " & ".join(sorted(s)))
    r["consequents"] = r["consequents"].map(lambda s: " & ".join(sorted(s)))
    return r.sort_values("lift", ascending=False, ignore_index=True)


def rule_trend(target: str = "j1.6", bars=None, df=None) -> pd.DataFrame:
    """Lift and support of each single-item rule 'item -> QUALIFIED' for every bar (long format)."""
    bars = bars or config.QUALIFIED_BARS[target]
    out = []
    for bar in bars:
        r = rules(target, bar, df=df, min_confidence=0.0)
        r = r[~r["antecedents"].str.contains("&")]
        out.append(r.assign(bar=bar)[["bar", "antecedents", "support", "confidence", "lift", "count"]])
    return pd.concat(out, ignore_index=True)
