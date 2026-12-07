"""Turn the model's most important sensors into control charts quality can watch.

For each top sensor, an individuals (I-MR) chart:
- Phase I (limits): the first `phase1_share` of lots that PASSED.
  centre = mean, sigma = average moving range / 1.128, limits = centre +/- 3 sigma.
- Phase II (monitoring): every later lot, checked with two Nelson rules:
    rule 1  one point beyond 3 sigma
    rule 2  nine points in a row on the same side of the centre line
- For each sensor: how much more often lots fail when the sensor signals.

Outputs: results/spc_summary.csv, results/spc_points.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from secom import data as sdata

RESULTS = Path("results")
D2 = 1.128  # bias constant for a moving range of two


def limits(x: pd.Series) -> tuple[float, float, float]:
    x = x.dropna()
    centre = float(x.mean())
    mr = x.diff().abs().dropna()
    sigma = float(mr.mean() / D2) if len(mr) else float("nan")
    return centre, centre - 3 * sigma, centre + 3 * sigma


def nelson_rule2(x: pd.Series, centre: float, run: int = 9) -> pd.Series:
    side = np.sign(x - centre).fillna(0)
    out = np.zeros(len(x), dtype=bool)
    count, prev = 0, 0
    for i, s in enumerate(side.to_numpy()):
        count = count + 1 if (s != 0 and s == prev) else (1 if s != 0 else 0)
        prev = s
        out[i] = count >= run
    return pd.Series(out, index=x.index)


def chart(df: pd.DataFrame, sensor: str, phase1_share: float = 0.3) -> tuple[dict, pd.DataFrame]:
    n1 = int(len(df) * phase1_share)
    phase1 = df.iloc[:n1]
    centre, lcl, ucl = limits(phase1.loc[phase1["fail"] == 0, sensor])
    pts = df[["lot_id", "timestamp", "fail", sensor]].rename(columns={sensor: "value"}).copy()
    pts["sensor"] = sensor
    pts["phase"] = np.where(np.arange(len(df)) < n1, "I (limits)", "II (monitoring)")
    pts["centre"], pts["lcl"], pts["ucl"] = centre, lcl, ucl
    pts["rule1"] = (pts["value"] > ucl) | (pts["value"] < lcl)
    pts["rule2"] = nelson_rule2(pts["value"], centre)
    pts["signal"] = pts["rule1"] | pts["rule2"]

    p2 = pts[(pts["phase"] == "II (monitoring)") & pts["value"].notna()]
    sig, quiet = p2[p2["signal"]], p2[~p2["signal"]]
    fr_sig = sig["fail"].mean() if len(sig) else float("nan")
    fr_quiet = quiet["fail"].mean() if len(quiet) else float("nan")
    summary = {
        "sensor": sensor, "centre": centre, "lcl": lcl, "ucl": ucl,
        "phase2_lots": len(p2), "signal_lots": len(sig), "signal_share": len(sig) / len(p2) if len(p2) else np.nan,
        "fail_rate_when_signal": fr_sig, "fail_rate_when_quiet": fr_quiet,
        "lift": fr_sig / fr_quiet if fr_quiet and not np.isnan(fr_sig) else np.nan,
        "failures_with_signal": int(sig["fail"].sum()), "failures_phase2": int(p2["fail"].sum()),
        "missing_share": float(df[sensor].isna().mean()),
    }
    return summary, pts


def run(raw: Path = sdata.RAW, out: Path = RESULTS, top_k: int = 5) -> pd.DataFrame:
    df = sdata.load(raw)
    imp = pd.read_csv(out / "sensor_importance.csv")
    top = imp[imp["importance_mean"] > 0].head(top_k)["sensor"].tolist() or imp.head(top_k)["sensor"].tolist()
    rows, points = [], []
    for s in top:
        summ, pts = chart(df, s)
        rows.append(summ)
        points.append(pts)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "spc_summary.csv", index=False)
    pd.concat(points).to_csv(out / "spc_points.csv", index=False)
    print(summary[["sensor", "signal_share", "fail_rate_when_signal", "fail_rate_when_quiet", "lift"]]
          .round(3).to_string(index=False))
    return summary


if __name__ == "__main__":
    run()
