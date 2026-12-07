"""Figures (docs/figures/) and the findings write-up (docs/findings.md) from results/."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from secom import data as sdata  # noqa: E402

RESULTS = Path("results")
DOCS = Path("docs")
INK, MUTED, ACCENT, ALERT = "#1f2937", "#9ca3af", "#2563eb", "#dc2626"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def figures(raw: Path, res: Path, figdir: Path) -> None:
    figdir.mkdir(parents=True, exist_ok=True)
    lots = pd.read_csv(res / "test_lot_scores.csv")
    test = json.loads((res / "test_metrics.json").read_text())

    fig, ax = plt.subplots(figsize=(5.5, 4))
    p, r, _ = precision_recall_curve(lots["fail"], lots["score"])
    ax.plot(r, p, color=ACCENT, lw=2, label=f"{test['model']} (PR-AUC {test['pr_auc']:.2f})")
    ax.axhline(lots["fail"].mean(), color=MUTED, ls="--", lw=1, label=f"No model ({lots['fail'].mean():.2f})")
    ax.set_xlabel("Recall (share of failures caught)")
    ax.set_ylabel("Precision (share of flags that fail)")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Precision-recall on the most recent 20% of lots")
    fig.tight_layout()
    fig.savefig(figdir / "pr_curve.png", dpi=150)
    plt.close(fig)

    sens = pd.read_csv(res / "cost_sensitivity.csv")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(sens["cost_ratio"], sens["cost_model"], marker="o", color=ACCENT, label="Model-guided inspection")
    ax.plot(sens["cost_ratio"], sens["cost_best_baseline"], marker="o", color=MUTED,
            label="Better of inspect-all / inspect-none")
    ax.set_xscale("log")
    ax.set_xlabel("Cost of a missed failure, in inspections")
    ax.set_ylabel("Total cost on test lots (inspections)")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Does the model pay for itself?")
    fig.tight_layout()
    fig.savefig(figdir / "cost_sensitivity.png", dpi=150)
    plt.close(fig)

    imp = pd.read_csv(res / "sensor_importance.csv").head(12)[::-1]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.barh(imp["sensor"], imp["importance_mean"], xerr=imp["importance_std"], color=ACCENT,
            error_kw={"ecolor": MUTED, "lw": 1})
    ax.set_xlabel("Drop in PR-AUC when the sensor is shuffled")
    _style(ax, "Sensors the model relies on (test lots)")
    fig.tight_layout()
    fig.savefig(figdir / "sensor_importance.png", dpi=150)
    plt.close(fig)

    df = sdata.load(raw)
    wk = df.set_index("timestamp")["fail"].resample("W").agg(["mean", "count"])
    wk = wk[wk["count"] >= 5]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(wk.index, wk["mean"], color=INK, lw=1.5)
    cut = pd.to_datetime(test["test_period"][0])
    ax.axvline(cut, color=MUTED, ls="--", lw=1)
    ax.text(cut, ax.get_ylim()[1] * 0.95, "  test period", color=MUTED, fontsize=8, va="top")
    ax.set_ylabel("Failure rate")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _style(ax, "Weekly failure rate (weeks with 5+ lots)")
    fig.tight_layout()
    fig.savefig(figdir / "failure_rate_by_week.png", dpi=150)
    plt.close(fig)

    pts = pd.read_csv(res / "spc_points.csv", parse_dates=["timestamp"])
    for s in pts["sensor"].unique()[:3]:
        d = pts[pts["sensor"] == s]
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(d["timestamp"], d["value"], color=MUTED, lw=0.8, zorder=1)
        ok = d[d["fail"] == 0]
        bad = d[d["fail"] == 1]
        ax.scatter(ok["timestamp"], ok["value"], s=6, color=INK, zorder=2, label="Pass")
        ax.scatter(bad["timestamp"], bad["value"], s=14, color=ALERT, zorder=3, label="Fail")
        for y, ls in ((d["centre"].iloc[0], "-"), (d["ucl"].iloc[0], "--"), (d["lcl"].iloc[0], "--")):
            ax.axhline(y, color=ACCENT, ls=ls, lw=1)
        p1_end = d.loc[d["phase"] == "I (limits)", "timestamp"].max()
        ax.axvline(p1_end, color=MUTED, ls=":", lw=1)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        _style(ax, f"Control chart, sensor {s} (limits from early passing lots)")
        fig.tight_layout()
        fig.savefig(figdir / f"control_chart_{s}.png", dpi=150)
        plt.close(fig)


def findings(res: Path, out: Path) -> None:
    t = json.loads((res / "test_metrics.json").read_text())
    comp = pd.read_csv(res / "model_comparison.csv")
    sens = pd.read_csv(res / "cost_sensitivity.csv")
    spc = pd.read_csv(res / "spc_summary.csv")
    imp = pd.read_csv(res / "sensor_importance.csv")
    caught = t["tp"]
    fails = t["tp"] + t["fn"]
    base = min(t["cost_inspect_none"], t["cost_inspect_all"])
    saving = 1 - t["cost_model"] / base if base else np.nan
    sc = t["screen"]

    comp_md = "\n".join(
        f"| {r.model} | {r.pr_auc_mean:.3f} ± {r.pr_auc_std:.3f} | {r.roc_auc_mean:.3f} | "
        f"{r.recall_at_capacity_mean:.0%} |" for r in comp.itertuples())
    sens_md = "\n".join(
        f"| {int(r.cost_ratio)}x | {r.inspect_share:.0%} | {r.failures_caught} of {r.failures} | "
        f"{r.cost_model:,.0f} | {r.cost_best_baseline:,.0f} |" for r in sens.itertuples())
    def p(x):
        return "n/a" if pd.isna(x) else f"{x:.0%}"

    spc_md = "\n".join(
        f"| {r.sensor} | {p(r.signal_share)} | {p(r.fail_rate_when_signal)} | {p(r.fail_rate_when_quiet)} | "
        f"{'n/a' if pd.isna(r.lift) else f'{r.lift:.1f}x'} |" for r in spc.itertuples())
    top = ", ".join(imp.head(5)["sensor"])
    lifts = spc["lift"].dropna()
    strong = spc[(spc["lift"] >= 2) & (spc["signal_lots"] >= 5)]["sensor"].tolist()
    if strong:
        spc_heading = "Sensors to watch"
        spc_verdict = (f"Charts for {', '.join(strong)} are worth adding to line monitoring: lots fail at least twice "
                       "as often when they signal.")
    else:
        spc_heading = "Single-sensor control charts are not enough"
        med = f"{lifts.median():.1f}x" if len(lifts) else "n/a"
        spc_verdict = ("None of the top sensors works as a stand-alone alarm: the failure-rate lift when a chart "
                       f"signals is {med} at the median, and some sensors fail *less* often when they signal. "
                       "What signal there is comes from combinations of sensors, which a multivariate model can "
                       "use and one-at-a-time charts cannot.")

    text = f"""# Findings

Generated by `make report` from `results/`. All test figures are on the most recent
{t['test_lots']} lots ({t['test_period'][0][:10]} to {t['test_period'][1][:10]}), which no model saw while being built.

## Headline

- **{t['model']}** ranked best in time-ordered cross-validation.
- On the held-out recent lots it reached **PR-AUC {t['pr_auc']:.2f}** against {t['fail_rate']:.2f} for no model
  (ROC-AUC {t['roc_auc']:.2f}).
- Inspecting the {t['capacity']:.0%} of lots the model ranks riskiest would catch
  **{t['recall_at_capacity']:.0%} of failures**, against {t['capacity']:.0%} for random inspection.
- At a cost ratio of {t['cost_ratio']:.0f}:1 (a missed failure costs {t['cost_ratio']:.0f} inspections), the
  policy chosen on development lots was to inspect the riskiest {t['inspect_share']:.0%} of lots. On the test lots it
  flagged {t['flagged']}, caught {caught} of {fails} failures, and
  cost {t['cost_model']:,.0f} inspection-units against {base:,.0f} for the better of inspect-all or inspect-none
  ({saving:.0%} {'lower' if saving >= 0 else 'higher'}).

## Model comparison (5-fold expanding-window CV on the first 80% of lots)

| Model | PR-AUC (mean ± sd) | ROC-AUC | Failures caught at {t['capacity']:.0%} capacity |
|---|---:|---:|---:|
{comp_md}

Feature screening (fitted inside each training fold): {sc['sensors_in']} sensors in,
{sc['dropped_missing']} dropped for >50% missing, {sc['dropped_constant']} constant,
{sc['dropped_correlated']} near-duplicates (|r| > 0.95), {sc['sensors_kept']} kept.

## How the decision depends on the cost assumption

| Missed failure cost | Inspect riskiest | Failures caught | Model cost | Best no-model cost |
|---:|---:|---:|---:|---:|
{sens_md}

## {spc_heading}

Most important to the model on test lots: {top}.
Each was put on an I-MR control chart (limits from early passing lots, Nelson rules 1 and 2) to see whether
quality could watch it on its own.

{spc_verdict}

| Sensor | Lots signalling | Fail rate when signalling | Fail rate otherwise | Lift |
|---|---:|---:|---:|---:|
{spc_md}

## Limits

- SECOM sensors are anonymised, so the analysis says *which* signals matter, not what they measure.
- {fails} failures in the test period is a small sample, and CV PR-AUC varies a lot between folds, so treat the
  lift over no model as directional rather than precise.
- The cost ratio is an assumption. The table above shows the decision at five values.
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)


def run(raw: Path = sdata.RAW, res: Path = RESULTS, docs: Path = DOCS) -> None:
    figures(raw, res, docs / "figures")
    findings(res, docs / "findings.md")
    print(f"wrote {docs / 'findings.md'} and figures")


if __name__ == "__main__":
    run()
