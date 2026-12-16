"""flexpool's `ridge` model: the price history in, nine deciles per quarter-hour out.

Source: https://github.com/hupe1980/flexpool (crates/flexpool-forecast/src/ridge.rs). The binary is
put beside the environment's python by install.sh, which builds it from a pinned commit. It makes no network request.
"""
import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from fl_io import write_output

FLEXPOOL = Path(sys.executable).parent / "flexpool"  # not resolve(): the venv python is a symlink


def forecast(history: pd.DataFrame, horizon: int) -> tuple:
    """(median, deciles) for the `horizon` quarter-hours after `history`."""
    rows = history.sort_values("time_utc")
    times = pd.to_datetime(rows["time_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    csv = "start_utc,price_eur_mwh\n" + "".join(f"{t},{v:.4f}\n" for t, v in zip(times, rows["value"]))
    run = subprocess.run([FLEXPOOL, "forecast", "day", "--model", "ridge"], input=csv, capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(run.stderr.strip())
    out = pd.read_csv(io.StringIO(run.stdout))
    start = pd.Timestamp(times.iloc[-1]) + pd.Timedelta("15min")
    if len(out) != horizon or pd.Timestamp(out["start_utc"].iloc[0]) != start:
        raise RuntimeError(f"forecast {len(out)} quarter-hours from {out['start_utc'].iloc[0]}, not {horizon} from {start}")
    q = out.drop(columns="start_utc").to_numpy()
    return q[:, 4], q


if __name__ == "__main__":
    req = json.loads(Path(sys.argv[1]).read_text())
    if req["quantiles"] != [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        raise SystemExit(f"flexpool forecasts the nine deciles, not {req['quantiles']}")
    results, errors = {}, {}
    for key, history in pd.read_parquet(req["input"]).groupby("series", sort=False):
        try:
            results[key] = forecast(history, req["horizon"][key])
        except (RuntimeError, OSError) as e:
            errors[key] = str(e)
    write_output(req, results, errors)
