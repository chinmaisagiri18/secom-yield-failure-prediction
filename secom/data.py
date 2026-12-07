"""Download and parse the UCI SECOM dataset.

Source: McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C54305

secom.data         1,567 production lots x 590 anonymised process sensors, space separated, "NaN" for missing
secom_labels.data  one line per lot: -1 (pass) or 1 (fail), then a quoted timestamp "dd/mm/yyyy HH:MM:SS"
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
RAW = Path("data/raw")
LABEL_RE = re.compile(r'^(-?1)\s+"?(\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}:\d{2})"?$')


def download(dest: Path = RAW) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "secom.data").exists() and (dest / "secom_labels.data").exists():
        return dest
    r = requests.get(URL, timeout=120, headers={"User-Agent": "secom-portfolio-analysis/1.0"})
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for name in z.namelist():
            base = Path(name).name
            if base in ("secom.data", "secom_labels.data", "secom.names"):
                (dest / base).write_bytes(z.read(name))
    return dest


def load(raw: Path = RAW) -> pd.DataFrame:
    """One row per lot, in time order: lot_id, timestamp, fail (0/1), s000..s589."""
    X = pd.read_csv(raw / "secom.data", sep=r"\s+", header=None, na_values=["NaN"])
    X.columns = [f"s{i:03d}" for i in range(X.shape[1])]
    lines = (raw / "secom_labels.data").read_text().strip().splitlines()
    parsed = [LABEL_RE.match(line.strip()) for line in lines]
    if not all(parsed):
        bad = next(i for i, m in enumerate(parsed) if not m)
        raise ValueError(f"unexpected label line {bad + 1}: {lines[bad]!r}")
    lab = pd.DataFrame({"label": [int(m.group(1)) for m in parsed]})
    ts = pd.to_datetime(pd.Series([m.group(2) for m in parsed]), format="%d/%m/%Y %H:%M:%S")
    if len(X) != len(lab):
        raise ValueError(f"{len(X)} sensor rows but {len(lab)} labels")
    df = pd.concat([pd.DataFrame({"lot_id": range(1, len(X) + 1), "timestamp": ts,
                                  "fail": (lab["label"] == 1).astype(int)}), X], axis=1)
    return df.sort_values(["timestamp", "lot_id"], kind="stable").reset_index(drop=True)


def sensor_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("s") and c[1:].isdigit()]


if __name__ == "__main__":
    d = load(download())
    print(f"{len(d):,} lots, {len(sensor_columns(d))} sensors, fail rate {d['fail'].mean():.1%}, "
          f"{d['timestamp'].min():%Y-%m-%d} to {d['timestamp'].max():%Y-%m-%d}")
