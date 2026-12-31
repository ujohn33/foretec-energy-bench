"""Tempus EU (Battex), day-ahead forecasts with covariates. Env: tempus.

A trained ensemble: Chronos-3 small fine-tuned on public European power data, and gradient-boosted trees, combined with
weights that are fixed in each release. Nothing is trained or chosen here.

The weights and the inference package `tempus_eu` are gated on Hugging Face under CC BY-NC-ND 4.0: the server reads them
with the HF_TOKEN of an account that has been given access. Both are pinned to the commit below.

Releases are named after their last day of training data. The package takes the newest one that ends before the issue
month (README, "Long history"), so the model never sees the month it forecasts, live or in a backtest.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from fl_cov import load_covariates
from fl_io import read_request, write_output

REPO, REVISION = "battex/Tempus-EU", "ff13587c1d67792eed595dca1ba4d1b58a2dc440"   # release 2026-08-31


def main() -> None:
    from huggingface_hub import snapshot_download
    sys.path.insert(0, snapshot_download(REPO, revision=REVISION, allow_patterns=["tempus_eu/*"]))
    from tempus_eu import TempusEU

    req, series = read_request()
    times = {k: pd.DatetimeIndex(g["time_utc"].sort_values()) for k, g in pd.read_parquet(req["input"]).groupby("series")}
    model = TempusEU.from_pretrained(REPO, revision=REVISION)
    forecast = model.predict({k: pd.Series(y, index=times[k]) for k, y in series.items()}, load_covariates(req),
                             issue_date=req["issue_date"], quantiles=req["quantiles"])
    results = {}
    for k, f in forecast.items():   # the runner wants every step after the history; those before delivery are not scored
        a = f.to_numpy()
        a = np.vstack([np.repeat(a[:1], req["horizon"][k] - len(a), axis=0), a])
        results[k] = (a[:, 0], a[:, 1:])
    write_output(req, results, model.errors)


if __name__ == "__main__":
    main()
