"""Tafsut (Tafsut-FM, November 2026), zero-shot. Env: tafsut.
Tafsut-FEV, the 103M backbone tuned for FEV-Bench, whose source corpus includes electricity load, prices, wind and
solar, through the tafsut package (pinned in scripts/install_model_envs.sh; code and weights MIT). It returns nine
quantiles, 0.1 ... 0.9, the benchmark's levels; the point forecast is the median. Series with the same horizon are
forecast in one batch, shorter histories padded with missing values in front.

With covariates=True the 50M Tafsut-Adapter refines the backbone's forecast with known-future covariates, one series
per pass: the compact covariate set (fl_cov.compact_features: NWP ensemble means/spreads, ENTSO-E load forecast where
the target gets it, fuel) cut to its first 12, own zone first, plus the four calendar columns, as past values over the
history and known values over the delivery day. The adapter reads at most 16 covariates and 8,192 history steps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fl_cov import calendar, compact_features, future_index, load_covariates, nonneg
from fl_io import read_request, write_output

BACKBONE = ("Tafsut-FM/tafsut-fev", "176b961ecd09407e723a5ed4f5c4a29cc45f2c74")
ADAPTER = ("Tafsut-FM/tafsut-adapter", "587d4fb8b49e58889f4a69d8d2a40f064c84739e")


def covariate_frame(req: dict, cov: pd.DataFrame, inp: pd.DataFrame, key: str) -> pd.DataFrame:
    """[history + horizon, k] known-future covariates of one series, as fl_simons."""
    zone, target = key.split("_")
    t_hist = pd.DatetimeIndex(inp.loc[inp["series"] == key, "time_utc"].sort_values())
    index = t_hist.append(future_index(t_hist[-1], req["horizon"][key]))
    cols = compact_features(cov.columns, zone, target)[:12]
    values = cov.reindex(index)[cols].interpolate(limit_direction="both")
    return pd.concat([values, calendar(index)], axis=1)


def run(covariates: bool = False) -> None:
    from tafsut import TafsutAdapter, TafsutModel, forecast
    req, series = read_request()
    model = TafsutModel.from_pretrained(BACKBONE[0], revision=BACKBONE[1], device="cpu")
    levels = tuple(float(q) for q in model.cfg.quantiles)
    if levels != tuple(req["quantiles"]):
        raise SystemExit(f"Tafsut forecasts the quantiles {levels}, the request asks for {req['quantiles']}")
    results = {}
    if covariates:
        adapter = TafsutAdapter.from_pretrained(ADAPTER[0], revision=ADAPTER[1], device="cpu")
        cov, inp = load_covariates(req), pd.read_parquet(req["input"])
        for key, y in series.items():
            h = req["horizon"][key]
            y = np.asarray(y, dtype=np.float32)
            c = covariate_frame(req, cov, inp, key).to_numpy(np.float32).T   # (k, T + h)
            if c.shape[1] != len(y) + h:
                raise SystemExit(f"{key}: {c.shape[1]} covariate steps for {len(y)} history + {h} horizon")
            q = forecast(model, y, h, adapter=adapter, past_covariates=c[None, :, :len(y)],
                         future_covariates=c[None, :, len(y):])[0].numpy().astype(float)   # (h, 9)
            results[key] = nonneg(key, q[:, 4], np.sort(q, axis=1))
    else:
        by_horizon = {}
        for key in series:
            by_horizon.setdefault(req["horizon"][key], []).append(key)
        for h, keys in by_horizon.items():
            n = max(len(series[k]) for k in keys)
            x = np.full((len(keys), n), np.nan, dtype=np.float32)
            for i, k in enumerate(keys):
                x[i, n - len(series[k]):] = series[k]
            q = forecast(model, x, h).numpy().astype(float)   # (B, h, 9)
            for i, k in enumerate(keys):
                results[k] = nonneg(k, q[i, :, 4], np.sort(q[i], axis=1))
    write_output(req, results)
