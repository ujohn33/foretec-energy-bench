"""ChakraTS-OS-10M (YHat Labs, November 2026), zero-shot. Env: yhatmodels.

Through YHat Labs' package `yhatmodels` (pinned in scripts/install_model_envs.sh); weights from the Hub repo pinned
below. A 10.6M-parameter decoder-only transformer that reads a series together with its covariates (attention across
time and across the series' variables). Its default preset ("pro") reads the history at every patch size the model was
trained on and averages the forecasts. The native quantile grid (0.01, 0.05, ..., 0.95, 0.99) holds the benchmark's
nine levels, so nothing is interpolated; the point forecast is the median.

Every series gets the delivery zone's calendar (quarter-hour of day as sine and cosine, day of week, weekend;
fl_cov.calendar) as known covariates over the history and the delivery day. With covariates=True the compact covariate
set (NWP ensemble means/spreads, ENTSO-E load forecast where the target gets it, fuel; fl_cov.compact_features) joins
them, read the same way.

CPU time: the preset's context window is capped at MAX_CONTEXT steps (8192; CHAKRATS_MAX_CONTEXT overrides, 0 keeps the
package's 32768). A finer patch size reads the history only while it fits the window scaled to that size, so with 28
days of quarter-hours the cap keeps patch sizes 16 and 8 and drops 4 and 2, whose long token sequences were most of the
run time on CPU. Measured on a 4-thread CPU over a 24-series day: 6-8 times faster (history only and with
covariates); on 30 German days (load, solar, wind, price, 28-day history) the mean rel_mae against naive_weekly moved
from 0.975 to 0.976.

Licence: code Apache-2.0; weights under the ChakraTS non-commercial licence (free for research, evaluation and
benchmarks). The licence is accepted once with a yhatlabs.com account at
https://yhatlabs.com/models/license?license=chakra-nc-1.0&model=ChakraTS-OS-10M; the token that page shows goes in
YHAT_MODELS_TOKEN in /root/.env and is checked once, before the first download.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from fl_cov import calendar, future_index, load_covariates, nonneg, series_frames
from fl_io import read_request, write_output

REPO, REVISION = "yhatlabs/ChakraTS-OS-10M", "a3e12f05a8fbe937421dcd3979d1a0fc07d198b2"
MAX_CONTEXT = int(os.environ.get("CHAKRATS_MAX_CONTEXT", "8192"))


def run(covariates: bool = False) -> None:
    os.environ.setdefault("YHATMODELS_NO_BROWSER", "1")   # a server run never waits on a browser for the licence step
    from yhatmodels import ChakraTS
    req, series = read_request()
    model = ChakraTS.from_pretrained(REPO, revision=REVISION, device="cpu")
    if MAX_CONTEXT:
        model.presets = {name: dict(settings, max_context=MAX_CONTEXT) for name, settings in model.presets.items()}
    inp = pd.read_parquet(req["input"])
    cov = load_covariates(req) if covariates else None
    levels = list(req["quantiles"])
    results = {}
    for key, y in series.items():
        h = req["horizon"][key]
        t_hist = pd.DatetimeIndex(inp.loc[inp["series"] == key, "time_utc"].sort_values())
        cal = calendar(t_hist.append(future_index(t_hist[-1], h)))
        known = {c: cal[c].to_numpy(np.float32) for c in cal.columns}
        if covariates:
            _, _, cp, cf, names = series_frames(req, cov, inp, key)
            known |= {n: np.concatenate([cp[:, j], cf[:, j]]) for j, n in enumerate(names)}
        q = np.asarray(model.forecast(np.asarray(y, dtype=np.float32), h, quantiles=levels, known=known), dtype=float)   # (H, Q)
        q = np.sort(q, axis=1)
        results[key] = nonneg(key, q[:, levels.index(0.5)], q)
    write_output(req, results)
