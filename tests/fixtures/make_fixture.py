"""Write a small SYNTHETIC dataset in the UCI SECOM file format, for tests and CI.

Invented numbers. 500 lots x 80 sensors, about 7% failures. Failures depend on
s003, s017 and on s040 going missing, so tests can check the model finds them.
Run: python tests/fixtures/make_fixture.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
N, P = 500, 80
OUT = Path(__file__).parent / "secom_sample"


def build():
    X = rng.normal(0, 1, size=(N, P))
    X[:, 10] = 5.0                                    # constant sensor
    X[:, 11] = X[:, 3] * 2 + rng.normal(0, 0.01, N)    # near-duplicate of s003
    X[:, 60:66][rng.random((N, 6)) < 0.7] = np.nan     # mostly missing sensors
    miss40 = rng.random(N) < 0.15
    X[miss40, 40] = np.nan
    X[:, 20:30][rng.random((N, 10)) < 0.03] = np.nan   # scattered gaps
    drift = np.linspace(0, 0.8, N)                     # slow drift in s003
    X[:, 3] += drift
    logit = -3.6 + 1.3 * X[:, 3] - 1.1 * X[:, 17] + 1.5 * miss40
    fail = rng.random(N) < 1 / (1 + np.exp(-logit))
    ts = pd.date_range("2008-07-19 11:55", periods=N, freq="7h")
    return X, fail, ts


if __name__ == "__main__":
    X, fail, ts = build()
    OUT.mkdir(exist_ok=True)
    with open(OUT / "secom.data", "w") as f:
        for row in X:
            f.write(" ".join("NaN" if np.isnan(v) else f"{v:.4f}" for v in row) + "\n")
    with open(OUT / "secom_labels.data", "w") as f:
        for y, t in zip(fail, ts):
            f.write(f'{1 if y else -1} "{t:%d/%m/%Y %H:%M:%S}"\n')
    print(f"wrote {OUT}: {N} lots, {int(fail.sum())} failures")
