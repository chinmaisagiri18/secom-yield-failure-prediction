"""Compare models with time-ordered cross-validation, pick an inspection threshold
by cost, and evaluate once on the most recent 20% of lots.

Design choices
- Lots are in time order. The test set is the LAST 20% of lots, and cross-validation
  on the first 80% uses expanding windows (TimeSeriesSplit), so no model ever
  sees the future. A random split would overstate performance on drifting process data.
- About 7% of lots fail, so accuracy is meaningless. The main metric is PR-AUC
  (average precision); the business metric is the share of failures caught when
  quality can only inspect a fixed share of lots ("recall at capacity").
- The inspection policy is "inspect the riskiest q% of lots". q is chosen on
  out-of-fold predictions for the development lots to minimise expected cost,
  where a missed failure costs `cost_ratio` inspections. The ratio is an
  assumption, so the report shows how the answer moves with it.

Outputs go to results/.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from secom import data as sdata
from secom.features import SensorScreen, preprocessor

RESULTS = Path("results")
TEST_SHARE = 0.20
CAPACITY = 0.10  # quality can inspect 10% of lots
SEED = 42


def _l1_logistic(C: float) -> LogisticRegression:
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 8):
        return LogisticRegression(l1_ratio=1.0, solver="saga", C=C, class_weight="balanced", max_iter=5000)
    return LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced", max_iter=5000)


def models() -> dict[str, Pipeline]:
    return {
        "Baseline (no model)": Pipeline([("screen", SensorScreen()),
                                         ("clf", DummyClassifier(strategy="prior"))]),
        "Logistic regression (L1)": Pipeline([("prep", preprocessor()), ("clf", _l1_logistic(0.05))]),
        "Random forest": Pipeline([("prep", preprocessor()),
                                   ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                                                  max_features="sqrt",
                                                                  class_weight="balanced_subsample",
                                                                  n_jobs=-1, random_state=SEED))]),
        "Gradient boosting": Pipeline([("screen", SensorScreen()),
                                       ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250,
                                                                              max_leaf_nodes=15,
                                                                              l2_regularization=1.0,
                                                                              class_weight="balanced",
                                                                              random_state=SEED))]),
    }


def recall_at_capacity(y, score, capacity=CAPACITY) -> float:
    y, score = np.asarray(y), np.asarray(score)
    if y.sum() == 0:
        return float("nan")
    k = max(1, int(round(capacity * len(y))))
    top = np.argsort(-score, kind="stable")[:k]
    return float(y[top].sum() / y.sum())


def metrics(y, score) -> dict:
    y = np.asarray(y)
    both = 0 < y.sum() < len(y)
    return {
        "pr_auc": float(average_precision_score(y, score)) if both else float("nan"),
        "roc_auc": float(roc_auc_score(y, score)) if both else float("nan"),
        "recall_at_capacity": recall_at_capacity(y, score),
        "fail_rate": float(y.mean()),
    }


def flag_top(score, share: float) -> np.ndarray:
    """Flag the riskiest `share` of lots (the policy: inspect the top q% of each batch)."""
    score = np.asarray(score)
    k = int(round(share * len(score)))
    flag = np.zeros(len(score), dtype=bool)
    flag[np.argsort(-score, kind="stable")[:k]] = True
    return flag


def expected_cost(y, flag, cost_ratio) -> float:
    """Cost in units of one inspection: every flagged lot is inspected, every missed failure costs cost_ratio."""
    y, flag = np.asarray(y), np.asarray(flag, dtype=bool)
    return float(flag.sum() + cost_ratio * ((y == 1) & ~flag).sum())


def best_share(y, score, cost_ratio) -> float:
    """Share of lots to inspect that minimises expected cost (0 = inspect none, 1 = inspect all)."""
    y = np.asarray(y)[np.argsort(-np.asarray(score), kind="stable")]
    n = len(y)
    missed = y.sum() - np.concatenate([[0], np.cumsum(y)])  # failures missed when flagging the top k
    cost = np.arange(n + 1) + cost_ratio * missed
    return float(int(np.argmin(cost)) / n)


def _screen(model: Pipeline) -> SensorScreen:
    steps = model.named_steps
    return steps["prep"].named_steps["screen"] if "prep" in steps else steps["screen"]


@dataclass
class Split:
    dev: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, test_share: float = TEST_SHARE) -> Split:
    cut = int(round(len(df) * (1 - test_share)))
    return Split(df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True))


def cross_validate(dev: pd.DataFrame, sensors: list[str], n_splits: int = 5):
    tss = TimeSeriesSplit(n_splits=n_splits)
    X, y = dev[sensors], dev["fail"].to_numpy()
    rows, oof = [], {}
    for name, pipe in models().items():
        pred = np.full(len(dev), np.nan)
        for fold, (tr, va) in enumerate(tss.split(X), start=1):
            if y[tr].sum() == 0:
                continue
            m = clone(pipe).fit(X.iloc[tr], y[tr])
            pred[va] = m.predict_proba(X.iloc[va])[:, 1]
            rows.append({"model": name, "fold": fold, "train_lots": len(tr), "valid_lots": len(va),
                         **metrics(y[va], pred[va])})
        oof[name] = pred
    folds = pd.DataFrame(rows)
    summary = (folds.groupby("model")[["pr_auc", "roc_auc", "recall_at_capacity"]]
               .agg(["mean", "std"]).round(4))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.sort_values("pr_auc_mean", ascending=False).reset_index()
    return folds, summary, oof


def run(raw: Path = sdata.RAW, out: Path = RESULTS, cost_ratio: float = 20.0,
        n_splits: int = 5, perm_repeats: int = 5) -> dict:
    df = sdata.load(raw)
    sensors = sdata.sensor_columns(df)
    split = time_split(df)
    out.mkdir(parents=True, exist_ok=True)

    folds, summary, oof = cross_validate(split.dev, sensors, n_splits)
    folds.to_csv(out / "cv_folds.csv", index=False)
    summary.to_csv(out / "model_comparison.csv", index=False)
    best = next(m for m in summary["model"] if m != "Baseline (no model)")

    # threshold from out-of-fold predictions on the development lots only
    mask = ~np.isnan(oof[best])
    y_oof, s_oof = split.dev["fail"].to_numpy()[mask], oof[best][mask]
    share = best_share(y_oof, s_oof, cost_ratio)

    # refit on all development lots, score the held-out recent lots once
    model = clone(models()[best]).fit(split.dev[sensors], split.dev["fail"])
    y_test = split.test["fail"].to_numpy()
    s_test = model.predict_proba(split.test[sensors])[:, 1]
    flag = flag_top(s_test, share)
    tn, fp, fn, tp = confusion_matrix(y_test, flag, labels=[0, 1]).ravel()
    test = {
        "model": best,
        "dev_lots": len(split.dev), "test_lots": len(split.test),
        "dev_period": [str(split.dev["timestamp"].min()), str(split.dev["timestamp"].max())],
        "test_period": [str(split.test["timestamp"].min()), str(split.test["timestamp"].max())],
        **metrics(y_test, s_test),
        "capacity": CAPACITY,
        "cost_ratio": cost_ratio, "inspect_share": share,
        "flagged": int(flag.sum()), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "cost_model": expected_cost(y_test, flag, cost_ratio),
        "cost_inspect_none": float(cost_ratio * y_test.sum()),
        "cost_inspect_all": float(len(y_test)),
        "screen": _screen(model).report_,
    }
    (out / "test_metrics.json").write_text(json.dumps(test, indent=2, default=float))

    # how the decision moves with the cost assumption (threshold always chosen on dev)
    sens = []
    for r in (5, 10, 20, 50, 100):
        q = best_share(y_oof, s_oof, r)
        f = flag_top(s_test, q)
        sens.append({"cost_ratio": r, "inspect_share": q, "share_flagged": float(f.mean()),
                     "failures_caught": int((f & (y_test == 1)).sum()), "failures": int(y_test.sum()),
                     "cost_model": expected_cost(y_test, f, r),
                     "cost_best_baseline": float(min(r * y_test.sum(), len(y_test)))})
    pd.DataFrame(sens).to_csv(out / "cost_sensitivity.csv", index=False)

    lots = split.test[["lot_id", "timestamp", "fail"]].assign(score=s_test, flagged=flag.astype(int))
    lots.to_csv(out / "test_lot_scores.csv", index=False)

    # which sensors matter on unseen lots: permutation importance, scored by PR-AUC
    kept = _screen(model).kept_
    pi = permutation_importance(model, split.test[sensors], y_test, scoring="average_precision",
                                n_repeats=perm_repeats, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"sensor": sensors, "importance_mean": pi.importances_mean,
                        "importance_std": pi.importances_std})
    imp = imp[imp["sensor"].isin(kept)].sort_values("importance_mean", ascending=False)
    imp.to_csv(out / "sensor_importance.csv", index=False)
    print(summary.to_string(index=False))
    print(json.dumps({k: test[k] for k in ("model", "pr_auc", "roc_auc", "recall_at_capacity",
                                            "flagged", "tp", "fn")}, default=float))
    return {"summary": summary, "test": test, "importance": imp, "lots": lots}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=sdata.RAW)
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--cost-ratio", type=float, default=20.0)
    args = ap.parse_args()
    run(args.raw, args.out, args.cost_ratio)


if __name__ == "__main__":
    main()
