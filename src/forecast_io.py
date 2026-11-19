"""Save, load and check forecast files: the hand-off from forecasting methods to the simulator.

Every forecasting method (benchmarks, ARIMA/ETS, LightGBM point and quantile) saves its forecasts in
the same table, one parquet file per method in data/processed/forecasts/. The simulator and the
scoring code read from there. The format is described in data/FORECASTS.md.

Example:
    import sys; sys.path.append("src")
    from forecast_io import write_forecasts, read_forecasts, check_forecasts, required_keys
    write_forecasts(fc, "ma4")                     # saves, or replaces the last ma4 run
    write_forecasts(fc, "ma4", overwrite=False)    # stop instead if ma4 already exists
    fc = read_forecasts(["ma4", "lightgbm"])
    report = check_forecasts(fc, required=required_keys(features_df))

Run the checker on saved files from the repo root:
    python src/forecast_io.py check ma4 lightgbm
"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

import duckdb
import numpy as np
import pandas as pd

FORECAST_DIR = os.path.join("data", "processed", "forecasts")
COLUMNS = ["store_nbr", "item_nbr", "origin_wk", "horizon", "method", "quantile", "prediction"]
OPTIONAL_COLUMNS = ["fit_end_wk"]
HORIZONS = (1, 2, 3, 4)
QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99)
KEY = ["store_nbr", "item_nbr", "origin_wk", "horizon", "method", "quantile"]
METHOD_NAME = re.compile(r"^[a-z0-9_]+$")

# Origins the simulator needs: orders placed from the last val3 week (delivery from the first calib
# week) through the second to last test week (delivery in the last test week).
SIM_FIRST_ORIGIN = pd.Timestamp("2016-08-08")
SIM_LAST_ORIGIN = pd.Timestamp("2017-07-31")
SCORED_BLOCKS = ("val1", "val2", "val3")


def _path(method, forecast_dir=FORECAST_DIR):
    return os.path.join(forecast_dir, f"{method}.parquet")


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def _standardize(df):
    """Return a copy with the agreed column order and types."""
    out = df.copy()
    out["store_nbr"] = out["store_nbr"].astype("int16")
    out["item_nbr"] = out["item_nbr"].astype("int32")
    out["origin_wk"] = pd.to_datetime(out["origin_wk"])
    out["horizon"] = out["horizon"].astype("int8")
    out["method"] = out["method"].astype(str)
    out["quantile"] = pd.to_numeric(out["quantile"]).astype("float64")
    out["prediction"] = pd.to_numeric(out["prediction"]).astype("float64")
    cols = COLUMNS[:]
    if "fit_end_wk" in out.columns:
        out["fit_end_wk"] = pd.to_datetime(out["fit_end_wk"])
        cols.append("fit_end_wk")
    return out[cols]


def check_forecasts(df, required=None, raise_on_error=False):
    """Check a forecast table and return {"errors": [...], "warnings": [...], "rows": n}.

    Checks: columns, horizons, quantile values, no missing or negative predictions, origin weeks are
    Mondays, no duplicate rows, quantiles do not cross, fit_end_wk (when present) is not after
    origin_wk, and, when `required` is given (see required_keys), no required row is missing.
    """
    errors, warnings = [], []
    missing_cols = [c for c in COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"missing columns: {missing_cols}")
        report = {"errors": errors, "warnings": warnings, "rows": len(df)}
        if raise_on_error:
            raise ValueError("; ".join(errors))
        return report
    extra = [c for c in df.columns if c not in COLUMNS + OPTIONAL_COLUMNS]
    if extra:
        warnings.append(f"extra columns are ignored when saving: {extra}")
    d = _standardize(df)

    bad_h = ~d["horizon"].isin(HORIZONS)
    if bad_h.any():
        errors.append(f"{bad_h.sum()} rows have a horizon outside 1 to 4")
    q = d["quantile"]
    bad_q = q.notna() & ~np.isclose(q.to_numpy()[:, None], np.array(QUANTILES)[None, :]).any(axis=1)
    if bad_q.any():
        errors.append(f"{bad_q.sum()} rows have a quantile other than blank or {QUANTILES}")
    if d["prediction"].isna().any():
        errors.append(f"{d['prediction'].isna().sum()} rows have a missing prediction")
    if not np.isfinite(d["prediction"].dropna()).all():
        errors.append("some predictions are infinite")
    if (d["prediction"] < 0).any():
        errors.append(f"{(d['prediction'] < 0).sum()} rows have a negative prediction")
    if (d["origin_wk"].dt.dayofweek != 0).any():
        errors.append(f"{(d['origin_wk'].dt.dayofweek != 0).sum()} origin_wk values are not Mondays")
    bad_names = sorted(m for m in d["method"].unique() if not METHOD_NAME.match(m))
    if bad_names:
        errors.append(f"method names must be lowercase letters, digits and _: {bad_names}")

    dup = d.duplicated(KEY, keep=False)
    if dup.any():
        errors.append(f"{dup.sum()} rows share the same store, item, origin, horizon, method and quantile")

    qrows = d[d["quantile"].notna()].sort_values(KEY)
    if len(qrows):
        grp = ["store_nbr", "item_nbr", "origin_wk", "horizon", "method"]
        step = qrows.groupby(grp, sort=False)["prediction"].diff()
        crossed = (step < -1e-9).sum()
        if crossed:
            errors.append(f"{crossed} quantile predictions are below the next lower quantile (crossing)")

    if "fit_end_wk" in d.columns:
        late = d["fit_end_wk"].isna() | (d["fit_end_wk"] > d["origin_wk"])
        if late.any():
            errors.append(f"{late.sum()} rows have fit_end_wk missing or after origin_wk "
                          "(the model saw weeks after the order was placed)")
    else:
        warnings.append("no fit_end_wk column, so the no-future-data check was skipped")

    if required is not None:
        r = required[["store_nbr", "item_nbr", "origin_wk", "horizon"]].drop_duplicates().copy()
        r["store_nbr"] = r["store_nbr"].astype("int16")
        r["item_nbr"] = r["item_nbr"].astype("int32")
        r["origin_wk"] = pd.to_datetime(r["origin_wk"])
        r["horizon"] = r["horizon"].astype("int8")
        series = set(map(tuple, r[["store_nbr", "item_nbr"]].drop_duplicates().to_numpy()))
        for (m, qv), g in d.groupby(["method", d["quantile"].fillna(-1)]):
            got = set(map(tuple, g[["store_nbr", "item_nbr", "origin_wk", "horizon"]].to_numpy()))
            have_series = {k[:2] for k in got}
            need = r[[ (a, b) in have_series for a, b in zip(r["store_nbr"], r["item_nbr"]) ]] \
                if have_series < series else r
            need_keys = set(map(tuple, need.to_numpy()))
            lacking = len(need_keys - got)
            label = f"{m}" + ("" if qv == -1 else f" q{qv:g}")
            if lacking:
                errors.append(f"{label}: {lacking} required rows have no forecast")
            if have_series < series:
                warnings.append(f"{label}: covers {len(have_series)} of {len(series)} required series")

    report = {"errors": errors, "warnings": warnings, "rows": len(d)}
    if raise_on_error and errors:
        raise ValueError("; ".join(errors))
    return report


def required_keys(features, horizons=HORIZONS, blocks=SCORED_BLOCKS, simulator=True, config_path=None):
    """Rows every method must forecast for the series in `features` (a load_features() result).

    Scoring: the score=True rows of each block in `blocks`, earthquake weeks kept (they are dropped
    at scoring time). Simulator: every origin from 2016-08-08 to 2017-07-31 for every series, even
    when the target week is excluded, because the simulator orders every week.
    Returns columns store_nbr, item_nbr, origin_wk, horizon.
    """
    from load_features import training_targets, CONFIG
    cfg = CONFIG if config_path is None else config_path
    parts = []
    for h in horizons:
        for b in blocks:
            if f"y_{h}" not in features.columns:
                raise KeyError(f"features has no y_{h}; load it with horizons including {h}")
            s = training_targets(features, h, [b], score=True, drop_earthquake=False, config_path=cfg)
            parts.append(s[["store_nbr", "item_nbr", "wk"]].assign(horizon=h))
        if simulator:
            w = features.loc[(features["wk"] >= SIM_FIRST_ORIGIN) & (features["wk"] <= SIM_LAST_ORIGIN),
                             ["store_nbr", "item_nbr", "wk"]]
            parts.append(w.assign(horizon=h))
    out = pd.concat(parts, ignore_index=True).rename(columns={"wk": "origin_wk"})
    return out.drop_duplicates().reset_index(drop=True)


def write_forecasts(df, method, overwrite=True, note=None, forecast_dir=FORECAST_DIR, required=None):
    """Check and save one method's forecasts to <forecast_dir>/<method>.parquet.

    Replaces an existing file for the same method by default, so the file is always the latest
    run, and prints which earlier run it replaced. Pass overwrite=False to stop instead of
    replacing. Refuses to save if check_forecasts finds an error. A run record (time, method, rows, fit_end_wk range, git commit, note) is stored
    in the file and can be read back with read_run_info(method).
    """
    if not METHOD_NAME.match(method):
        raise ValueError("method names must be lowercase letters, digits and _, e.g. lightgbm_q")
    df = df.copy()
    if "method" not in df.columns:
        df["method"] = method
    if set(df["method"].astype(str).unique()) != {method}:
        raise ValueError(f"the method column must be '{method}' on every row")
    path = _path(method, forecast_dir)
    existed = os.path.exists(path)
    if existed and not overwrite:
        raise FileExistsError(f"{path} already exists; pass overwrite=True to replace it")
    check_forecasts(df, required=required, raise_on_error=True)
    previous = read_run_info(method, forecast_dir) if existed else None
    d = _standardize(df)
    info = {
        "written_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "method": method,
        "rows": int(len(d)),
        "series": int(d[["store_nbr", "item_nbr"]].drop_duplicates().shape[0]),
        "horizons": sorted(int(h) for h in d["horizon"].unique()),
        "quantiles": sorted(float(q) for q in d["quantile"].dropna().unique()),
        "origin_range": [str(d["origin_wk"].min().date()), str(d["origin_wk"].max().date())],
        "fit_end_range": ([str(d["fit_end_wk"].min().date()), str(d["fit_end_wk"].max().date())]
                          if "fit_end_wk" in d.columns else None),
        "git_commit": _git_commit(),
        "note": note,
    }
    os.makedirs(forecast_dir, exist_ok=True)
    tmp = path + ".tmp"
    con = duckdb.connect()
    con.register("fc", d)
    meta = json.dumps(info).replace("'", "''")
    con.execute(f"COPY (SELECT * FROM fc ORDER BY store_nbr, item_nbr, origin_wk, horizon, quantile) "
                f"TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, KV_METADATA {{run_info: '{meta}'}})")
    con.close()
    os.replace(tmp, path)
    if existed:
        when = (previous or {}).get("written_at", "an earlier run")
        print(f"replaced {path} (previous version written {when})")
    else:
        print(f"saved {path}")
    return path


def read_run_info(method, forecast_dir=FORECAST_DIR):
    """The run record saved by write_forecasts for one method."""
    con = duckdb.connect()
    rows = con.execute("SELECT key, value FROM parquet_kv_metadata(?)", [_path(method, forecast_dir)]).fetchall()
    con.close()
    for k, v in rows:
        if (k.decode() if isinstance(k, bytes) else k) == "run_info":
            return json.loads(v.decode() if isinstance(v, bytes) else v)
    return None


def read_forecasts(methods=None, forecast_dir=FORECAST_DIR):
    """Load forecasts for the given methods (None loads every file in forecast_dir)."""
    if methods is None:
        methods = sorted(f[:-8] for f in os.listdir(forecast_dir) if f.endswith(".parquet"))
    con = duckdb.connect()
    frames = [con.execute("SELECT * FROM read_parquet(?)", [_path(m, forecast_dir)]).df() for m in methods]
    con.close()
    return _standardize(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame(columns=COLUMNS)


def _main(argv):
    if len(argv) < 2 or argv[0] != "check":
        print("usage: python src/forecast_io.py check <method> [<method> ...]")
        return 2
    status = 0
    for m in argv[1:]:
        rep = check_forecasts(read_forecasts([m]))
        info = read_run_info(m) or {}
        print(f"{m}: {rep['rows']:,} rows, written {info.get('written_at', '?')}, commit {info.get('git_commit', '?')}")
        for e in rep["errors"]:
            print(f"  ERROR   {e}")
        for w in rep["warnings"]:
            print(f"  warning {w}")
        if not rep["errors"]:
            print("  OK")
        status = status or (1 if rep["errors"] else 0)
    return status


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
