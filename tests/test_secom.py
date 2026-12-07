"""Tests on the synthetic fixture (tests/fixtures/secom_sample, UCI file format)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from secom import data, monitor, report, train
from secom.features import SensorScreen

FIX = Path(__file__).parent / "fixtures" / "secom_sample"


def test_load_parses_quoted_timestamps():
    df = data.load(FIX)
    assert len(df) == 500 and len(data.sensor_columns(df)) == 80
    assert df["timestamp"].notna().all() and df["timestamp"].is_monotonic_increasing
    assert set(df["fail"].unique()) <= {0, 1}


def test_bad_label_line_is_reported(tmp_path):
    for f in ("secom.data",):
        (tmp_path / f).write_text((FIX / f).read_text())
    lines = (FIX / "secom_labels.data").read_text().splitlines()
    lines[3] = "maybe 2008-07-19"
    (tmp_path / "secom_labels.data").write_text("\n".join(lines))
    with pytest.raises(ValueError, match="line 4"):
        data.load(tmp_path)


def test_screen_drops_constant_missing_and_duplicate():
    df = data.load(FIX)
    s = SensorScreen().fit(df[data.sensor_columns(df)])
    assert "s010" not in s.kept_                       # constant
    assert not {"s060", "s061"} & set(s.kept_)         # mostly missing
    assert ("s003" in s.kept_) != ("s011" in s.kept_)  # one of the duplicate pair
    assert s.report_["sensors_kept"] == len(s.kept_)


def test_time_split_keeps_order():
    df = data.load(FIX)
    sp = train.time_split(df)
    assert sp.dev["timestamp"].max() <= sp.test["timestamp"].min()
    assert len(sp.test) == 100


def test_cost_policy():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    score = np.array([.9, .8, .7, .1, .1, .1, .1, .1, .1, .1])
    assert train.best_share(y, score, cost_ratio=0.5) == 0.0   # failures are cheap: inspect nothing
    assert train.best_share(y, score, cost_ratio=20) == 0.3    # inspect the top 3 to catch both
    assert train.expected_cost(y, train.flag_top(score, 0.3), 20) == 3
    assert train.recall_at_capacity(y, score, capacity=0.1) == 0.5


def test_nelson_rule2():
    x = pd.Series([1.0] * 9 + [-1.0])
    r = monitor.nelson_rule2(x, centre=0.0)
    assert r.iloc[8] and not r.iloc[7] and not r.iloc[9]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    res = train.run(FIX, out, n_splits=3, perm_repeats=2)
    monitor.run(FIX, out, top_k=3)
    return out, res


def test_model_beats_baseline_and_finds_signal(results):
    out, res = results
    comp = res["summary"].set_index("model")
    best = res["test"]["model"]
    assert comp.loc[best, "pr_auc_mean"] > comp.loc["Baseline (no model)", "pr_auc_mean"]
    assert "s003" in res["importance"].head(5)["sensor"].tolist() or \
           "s011" in res["importance"].head(5)["sensor"].tolist()
    t = json.loads((out / "test_metrics.json").read_text())
    assert t["tp"] + t["fn"] == int(res["lots"]["fail"].sum())


def test_report_writes(results, tmp_path):
    out, _ = results
    report.run(FIX, out, tmp_path)
    text = (tmp_path / "findings.md").read_text()
    assert "## Headline" in text and "nan" not in text.lower().replace("n/a", "")
    assert (tmp_path / "figures" / "pr_curve.png").exists()
