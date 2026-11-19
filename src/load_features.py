"""Load the forecast-origin feature table built by scripts/05_build_features.py.

Example:
    import sys; sys.path.append("src")
    from load_features import load_features, training_targets, feature_columns
    df = load_features(sample_csv="data/processed/chosen_series_3000.csv", horizons=[2])
    fit = training_targets(df, h=2, splits=["train"])            # fold 1 training rows
    val = training_targets(df, h=2, splits=["val1"], score=True) # fold 1 scoring rows
    X, y = fit[feature_columns(df)], fit["target"]

Column meanings, timing rules and fold usage are in data/FEATURES.md. The full table is about
10 million rows by ~90 columns; select columns or filter to the 3,000 sample series with pandas.
"""
import os

import duckdb
import pandas as pd

FEATURES_DIR = os.path.join("data", "processed", "features")
CONFIG = os.path.join("config", "project.yaml")
HORIZONS = (1, 2, 3, 4)
KEY_COLUMNS = ["store_nbr", "item_nbr", "wk", "split"]
CATEGORICAL = ["split", "family", "city", "state", "store_type", "segment"]

# Split boundaries (inclusive Monday labels), used when config/project.yaml is not found.
DEFAULT_SPLITS = {
    "train": ("2014-04-07", "2015-11-09"), "val1": ("2015-11-16", "2016-02-08"),
    "val2": ("2016-02-15", "2016-05-09"), "val3": ("2016-05-16", "2016-08-08"),
    "calib": ("2016-08-15", "2017-02-06"), "test": ("2017-02-13", "2017-08-07"),
}


def _target_columns(h):
    return [f"y_{h}", f"y_{h}_capped", f"y_{h}_fit", f"y_{h}_fit_capped", f"target_end_wk_{h}", f"target_quake_{h}"]


def _is_target(col):
    return col.startswith("y_") or col.startswith("target_")


def load_features(features_dir=FEATURES_DIR, columns=None, horizons=None, sample_csv=None):
    """Return the feature table as a pandas DataFrame.

    columns:    feature columns to load (keys store_nbr, item_nbr, wk, split are always added).
                None loads every feature column.
    horizons:   target horizons to keep, e.g. [2] keeps y_2, y_2_capped, target_end_wk_2 and
                target_quake_2 and drops the other horizons' targets. None keeps all of them.
    sample_csv: path to a CSV with store_nbr and item_nbr (e.g. chosen_series_3000.csv); only
                those series are loaded.
    Text columns come back as pandas categoricals.
    """
    pattern = os.path.join(features_dir, "part-*.parquet")
    con = duckdb.connect()
    con.execute("SET threads=2")
    all_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pattern}')").fetchall()]
    keep_h = set(HORIZONS if horizons is None else horizons)
    target_keep = [c for h in sorted(keep_h) for c in _target_columns(h) if c in all_cols]
    if columns is None:
        cols = [c for c in all_cols if c not in KEY_COLUMNS and not _is_target(c)]
    else:
        missing = [c for c in columns if c not in all_cols]
        if missing:
            raise KeyError(f"not in the feature table: {missing}")
        cols = [c for c in columns if c not in KEY_COLUMNS and not _is_target(c)]
        target_keep += [c for c in columns if _is_target(c) and c not in target_keep]
    select = ", ".join(f'f."{c}"' for c in KEY_COLUMNS + target_keep + cols)
    sql = f"SELECT {select} FROM read_parquet('{pattern}') f"
    if sample_csv is not None:
        sql += (f" SEMI JOIN (SELECT DISTINCT store_nbr, item_nbr FROM read_csv_auto('{sample_csv}')) s"
                " ON f.store_nbr = s.store_nbr AND f.item_nbr = s.item_nbr")
    sql += " ORDER BY f.store_nbr, f.item_nbr, f.wk"
    df = con.execute(sql).df()
    con.close()
    for c in CATEGORICAL:
        if c in df.columns:
            df[c] = df[c].astype("category")
    return df


def split_bounds(config_path=CONFIG):
    """{split: (first_week, last_week)} as Timestamps, from the config when it exists."""
    splits = DEFAULT_SPLITS
    if config_path and os.path.exists(config_path):
        import yaml
        with open(config_path) as f:
            splits = {k: tuple(v) for k, v in yaml.safe_load(f)["splits"].items()}
    return {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in splits.items()}


def training_targets(df, h, splits, capped=False, drop_earthquake=None, config_path=CONFIG, score=False,
                     keep_dry_spell_zeros=True):
    """Rows usable as training targets or for scoring at horizon h within the given splits.

    Keeps rows whose origin week is in `splits`, whose target y_h is not NULL (no excluded week
    and not past the panel end), and whose whole target window t+1..t+h ends on or before the last
    week of the latest split in `splits`. That last rule is what stops fold leakage: a train-split
    origin in early November 2015 has a target that reaches into val1, so it is dropped from fold 1
    training but kept once val1 is part of the training data (fold 2).

    Pass contiguous splits for an expanding window, e.g. ["train", "val1"] for fold 2.
    Fitting target (Nov 18 decision): y_h_fit, where weeks inside a long dry spell count as their real
    zero sales and only supply gap weeks and the panel end make the target NULL. Pass
    keep_dry_spell_zeros=False to fit on y_h instead (dry spell weeks skipped, the Oct 17 rule).
    capped=True uses the capped version (y_h_fit_capped or y_h_capped; fitting only).
    drop_earthquake=True also drops rows whose target window touches an earthquake week
    (use for model selection on val2 and val3). Default: False when fitting, True when scoring.

    score=True selects rows for grading instead of fitting. Rows are picked by the weeks being
    forecast, not by the origin week: the first target week t+1 must be on or after the first week
    of `splits`, and the whole window t+1..t+h must end on or before its last week. So the origin
    in the last week before the block (for example 2015-11-09 for val1) is graded, and every week
    of the block is scored, which matches how the benchmarks are scored. Scoring always uses raw
    units, so capped=True is not allowed with score=True.
    Adds a column `target` and returns a copy.
    """
    bounds = split_bounds(config_path)
    splits = list(splits)
    unknown = [s for s in splits if s not in bounds]
    if unknown:
        raise KeyError(f"unknown splits: {unknown}")
    last_week = max(bounds[s][1] for s in splits)
    if score and capped:
        raise ValueError("score=True grades on raw units; capped=True is for fitting only")
    if drop_earthquake is None:
        drop_earthquake = score
    if score:
        ycol = f"y_{h}"
    else:
        base = f"y_{h}_fit" if keep_dry_spell_zeros and f"y_{h}_fit" in df.columns else f"y_{h}"
        ycol = f"{base}_capped" if capped else base
    if ycol not in df.columns:
        raise KeyError(f"{ycol} is not loaded; load the feature table with horizons including {h}")
    end = df[f"target_end_wk_{h}"] if f"target_end_wk_{h}" in df.columns else df["wk"] + pd.Timedelta(weeks=h)
    if score:
        first_week = min(bounds[s][0] for s in splits)
        first_target = df["wk"] + pd.Timedelta(weeks=1)
        mask = (first_target >= first_week) & df[ycol].notna() & (end <= last_week)
    else:
        mask = df["split"].isin(splits) & df[ycol].notna() & (end <= last_week)
    if drop_earthquake:
        mask &= ~df[f"target_quake_{h}"].astype(bool)
    out = df.loc[mask].copy()
    out["target"] = out[ycol]
    return out


def feature_columns(df, include_static_train=True):
    """Model input columns: everything except keys, targets and target masks.
    include_static_train=False also leaves out segment, seg_adi, seg_cv2 and seg_n_weeks, which are
    computed from the whole train split (see data/FEATURES.md)."""
    drop = set(KEY_COLUMNS) | {"target", "in_sample_3000"}
    if not include_static_train:
        drop |= {"segment", "seg_adi", "seg_cv2", "seg_n_weeks"}
    return [c for c in df.columns if c not in drop and not _is_target(c)]
