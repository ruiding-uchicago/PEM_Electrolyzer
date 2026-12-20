"""Command line: python -m pemwe_ml <command> [options]   (one JSON object or one CSV on stdout)

  info                                                              tables, tasks, feature sets
  train       --task --features --algorithm --profile --groups --data --out    fit one model, save it
  benchmark   --task --features ... --algorithms ... --profile --groups --data  algorithms x feature sets (CSV)
  importance  --task --features --method --algorithms ... --profile --data      score-weighted importance and rank
  predict     --model --input                                       predictions for MEA rows (CSV)
  explain     --model --method {builtin,permutation,shap,h,pdp,surrogate,tbrfa} [--pair F1 F2]
  rules       --target --bar --data                                 Apriori rules ranked by lift (CSV)
  correlate   --table --method --data                               descriptor correlation matrix (CSV)

--profile: quick (small grids) | full (search grids of the study) | paper (published hyper-parameters).
--data: CSV with the columns of the task's table (references/data.md), used in place of the shipped table.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import config


def main(argv=None):
    p = argparse.ArgumentParser(prog="pemwe_ml", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")

    def common(s, many=False, one_set=False):
        s.add_argument("--task", default="j1.9", choices=list(config.TASKS))
        if many:
            if one_set:
                s.add_argument("--features", default="full", choices=list(config.FEATURE_SETS))
            else:
                s.add_argument("--features", nargs="+", default=["full", "selected"],
                               choices=list(config.FEATURE_SETS))
            s.add_argument("--algorithms", nargs="+", default=None, choices=config.ALGORITHMS)
        else:
            s.add_argument("--features", default="selected", choices=list(config.FEATURE_SETS))
            s.add_argument("--algorithm", default="GB", choices=config.ALGORITHMS)
        s.add_argument("--profile", default="quick", choices=["quick", "full", "paper"])
        s.add_argument("--groups", metavar="COLUMN", default=config.SPLIT["groups"],
                       help="column whose values define grouped partitions and CV folds (default: none)")
        s.add_argument("--data", metavar="PATH", help="CSV used in place of the shipped table")

    t = sub.add_parser("train")
    common(t)
    t.add_argument("--out", default="model.pkl")
    b = sub.add_parser("benchmark")
    common(b, many=True)
    b.add_argument("--out", help="also write the full table (CV, train, test metrics, best_params) to this CSV")
    w = sub.add_parser("importance")
    common(w, many=True, one_set=True)
    w.add_argument("--method", default="builtin", choices=["builtin", "permutation", "shap"])

    q = sub.add_parser("predict")
    q.add_argument("--model", default="model.pkl")
    q.add_argument("--input", required=True,
                   help="CSV with descriptor columns (references/data.md) or a shipped table name")

    e = sub.add_parser("explain")
    e.add_argument("--model", default="model.pkl")
    e.add_argument("--method", default="builtin",
                   choices=["builtin", "permutation", "shap", "h", "pdp", "surrogate", "tbrfa"])
    e.add_argument("--pair", nargs=2, metavar=("F1", "F2"), default=["ic_anode", "anode_loading"])
    e.add_argument("--rows", type=int, help="row sample for h (default config.INTERPRET['h_rows'])")

    r = sub.add_parser("rules")
    r.add_argument("--target", default="j1.6", choices=list(config.QUALIFIED_BARS))
    r.add_argument("--bar", type=float, default=1.0, help="A cm-2 (j > bar) or uV h-1 (decay rate < bar)")
    r.add_argument("--data", metavar="PATH", help="CSV used in place of the shipped table")

    c = sub.add_parser("correlate")
    c.add_argument("--table", default="current_density", choices=["current_density", "durability"])
    c.add_argument("--method", default="pearson", choices=["pearson", "kendall", "spearman"])
    c.add_argument("--data", metavar="PATH", help="CSV used in place of the shipped table")
    a = p.parse_args(argv)

    if a.cmd == "info":
        from .data import summary
        print(json.dumps(summary(), indent=1))
    elif a.cmd == "train":
        from .train import fit
        m = fit(a.task, a.features, a.algorithm, a.profile, groups=a.groups, df=a.data)
        m.save(a.out)
        print(json.dumps({"saved": a.out, **m.summary()}, indent=1, default=str))
    elif a.cmd == "benchmark":
        from .train import benchmark
        table, _ = benchmark(a.task, a.features, a.algorithms, a.profile, groups=a.groups, df=a.data)
        if a.out:
            table.to_csv(a.out, index=False)
        key = config.SCORING[config.TASKS[a.task]["kind"]]
        cols = [c for c in ["feature_set", "algorithm", f"cv_{key}_mean", f"cv_{key}_std", f"test_{key}",
                            "test_rmse", "test_mae", "test_accuracy", "skipped"] if c in table.columns]
        table[cols].to_csv(sys.stdout, index=False, float_format="%.4f")
    elif a.cmd == "importance":
        from . import interpret
        from .train import benchmark
        table, fitted = benchmark(a.task, [a.features], a.algorithms, a.profile, groups=a.groups, df=a.data)
        res = interpret.weighted_importance({alg: m for (_, alg), m in fitted.items()}, a.method)
        print(json.dumps({
            "task": a.task, "feature_set": a.features, "method": a.method, "profile": a.profile,
            "weights": res["weights"].round(4).to_dict(),
            "weighted_mean": res["weighted_mean"].sort_values(ascending=False).round(3).to_dict(),
            "rank": res["weighted_rank"].sort_values().round(3).to_dict(),
            "per_model": {k: v.round(3).to_dict() for k, v in res["importance"].iterrows()},
            "skipped": {r["algorithm"]: r["skipped"] for _, r in table.iterrows() if r["skipped"]},
        }, indent=1))
    elif a.cmd == "predict":
        from . import data
        from .train import FittedModel
        m = FittedModel.load(a.model)
        X = data.load(a.input) if a.input in data.TABLES else data.read(a.input)
        X[f"pred_{m.task}"] = m.predict(X)
        X.to_csv(sys.stdout, index=False)
    elif a.cmd == "explain":
        from . import interpret
        from .train import FittedModel
        m = FittedModel.load(a.model)
        if a.method in ("builtin", "permutation"):
            interpret.importance(m, a.method).rename("importance").to_csv(sys.stdout)
        elif a.method == "shap":
            interpret.shap_values(m)[1].rename("mean_abs_shap").to_csv(sys.stdout)
        elif a.method == "h":
            res = interpret.h_statistic(m, n_rows=a.rows)          # pairwise matrix + total column
            res["pairwise"].assign(total=res["total"]).to_csv(sys.stdout, float_format="%.4f")
        elif a.method == "pdp":
            interpret.pdp2d(m, *a.pair).to_csv(sys.stdout)
        elif a.method == "surrogate":
            s = interpret.surrogate_tree(m)
            print(json.dumps({k: s[k] for k in ("params", "fidelity_train", "fidelity_test", "rules")},
                             indent=1, default=str))
        elif a.method == "tbrfa":
            res = interpret.tbrfa(m)
            print(json.dumps({"importance": json.loads(res["importance"].to_json(orient="index")),
                              "edges": json.loads(res["edges"].to_json(orient="records"))}, indent=1))
    elif a.cmd == "rules":
        from .mining import rules
        rules(a.target, a.bar, df=a.data).to_csv(sys.stdout, index=False)
    elif a.cmd == "correlate":
        from .mining import correlations
        correlations(a.table, a.method, df=a.data).to_csv(sys.stdout, float_format="%.3f")


if __name__ == "__main__":
    main()
