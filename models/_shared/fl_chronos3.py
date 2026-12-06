"""Chronos-3 (Amazon, December 2026), zero-shot. Env: chronos3 (chronos-forecasting 3, kept apart from Chronos-2's env).
chronos-3-small (156M, the size Amazon recommends for CPUs) with the pipeline's defaults (symmetric averaging, context
up to 32,768 steps, non-negative clipping where the history is non-negative). The benchmark's nine quantiles are among
its 103 native levels; the point forecast is the median. No text steering: it needs an LLM call per forecast.

Without covariates all series are forecast in one batch, as chronos2 does. With covariates=True each series gets the
compact covariate set (fl_cov.compact_features: NWP ensemble means/spreads, ENTSO-E load forecast where the target gets
it, fuel) as known-future covariates over the history and the delivery day, one series per call, as chronos2_cov does.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from fl_cov import compact_features, future_index, load_covariates, nonneg
from fl_io import max_horizon, read_request, write_output

REPO, REVISION = "amazon/chronos-3-small", "807c03969daac1d7048aa2af2b7dadcee11d4747"


def run(covariates: bool = False) -> None:
    from chronos import Chronos3Pipeline
    req, series = read_request()
    pipe = Chronos3Pipeline.from_pretrained(REPO, revision=REVISION, device_map="cpu", dtype=torch.float32)
    levels = list(req["quantiles"])
    mid = levels.index(0.5)
    results = {}
    if not covariates:
        keys = list(series)
        q, _ = pipe.predict_quantiles([np.asarray(series[k], dtype=np.float32) for k in keys],
                                      prediction_length=max_horizon(req), quantile_levels=levels)
        for k, qk in zip(keys, q):
            qk = qk.squeeze(0).float().numpy()   # (H, Q)
            results[k] = nonneg(k, qk[:, mid], np.sort(qk, axis=1))
    else:
        cov, inp = load_covariates(req), pd.read_parquet(req["input"])
        for key in series:
            zone, target = key.split("_")
            h = req["horizon"][key]
            t_hist = pd.DatetimeIndex(inp.loc[inp["series"] == key, "time_utc"].sort_values())
            t_fut = future_index(t_hist[-1], h)
            cols = compact_features(cov.columns, zone, target)
            c = cov.reindex(t_hist.append(t_fut))[cols].interpolate(limit_direction="both")
            item = {"target": np.asarray(series[key], dtype=np.float32),
                    "past_covariates": {n: c.loc[t_hist, n].to_numpy(np.float32) for n in cols},
                    "future_covariates": {n: c.loc[t_fut, n].to_numpy(np.float32) for n in cols}}
            q, _ = pipe.predict_quantiles([item], prediction_length=h, quantile_levels=levels)
            qk = q[0].squeeze(0).float().numpy()
            results[key] = nonneg(key, qk[:, mid], np.sort(qk, axis=1))
    write_output(req, results)
