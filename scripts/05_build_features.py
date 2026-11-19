"""Build the forecast-origin feature table for the machine learning models (chunk 2, owner A).

One row per series (store_nbr, item_nbr) and forecast origin week t, for every week in the panel.
The order is placed at the end of week t, so everything up to and including week t is known.
Targets are the total units over the next h weeks (t+1 .. t+h), h = 1 to 4, which matches the
agreed t+L arrival rule (an order at the end of week t with lead time L covers L weeks).

Run from the repo root:
    python scripts/05_build_features.py                      # writes data/processed/features/
    python scripts/05_build_features.py --out /some/dir      # writes somewhere else

Memory and threads are capped (DuckDB memory_limit 3GB, 2 threads) and DuckDB spills to a
file-backed work directory. Writes zstd parquet parts of about 15 MB and features_report.json
with the result of every check. Exits with code 1 if any check fails.

The SQL is in build_feature_tables() so tests/test_features.py can run it on a synthetic panel.
Column meanings, timing rules and fold usage are in data/FEATURES.md.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import duckdb
import numpy as np
import pandas as pd
import yaml

FEATURE_VERSION = "1.1"

# Columns built from the train split as a whole (static labels), so they are not "as of week t".
STATIC_TRAIN_COLUMNS = ["seg_n_weeks", "seg_adi", "seg_cv2", "segment"]
# Columns that legitimately read weeks after t because they are known in advance (calendar).
CALENDAR_AHEAD_COLUMNS = [
    "nat_holiday_days_next1", "nat_holiday_days_next4", "nat_event_days_next1", "nat_event_days_next4",
    "payday_days_next1", "payday_days_next4", "local_holiday_days_next1", "local_holiday_days_next4",
    "december_next1", "week_of_year_next1",
]


# The holidays file lists the earthquake itself as a national "Event" ("Terremoto Manabi", every day
# from 2016-04-16 to 2016-05-16), so calendar_weekly.national_event_days counts it. Nobody knew that in
# advance, so a "next week" event count would leak the earthquake. These are the national event days
# per week with the Terremoto rows removed (computed from raw/holidays_events.csv; only Mother's Day,
# 2016-05-08, is left). The build checks this table against the raw file when the raw file exists.
EARTHQUAKE_EVENT_FIX = {"2016-04-11": 0, "2016-04-18": 0, "2016-04-25": 0, "2016-05-02": 1,
                        "2016-05-09": 0, "2016-05-16": 0}


# ----------------------------------------------------------------------------------------------
# Settings read from config/project.yaml
# ----------------------------------------------------------------------------------------------
def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def feature_settings(cfg):
    """Everything the SQL needs, taken from the config."""
    fe = cfg["features"]
    lag_weeks = [int(k) for k in fe["lag_weeks"]]                # "k-th most recent known week"
    offsets = [k - 1 for k in lag_weeks]                         # k = 1 is week t itself
    horizons = sorted({1, *[int(h) for h in cfg["forecasting"]["cumulative_horizons_weeks"]]})
    return {
        "lag_offsets": offsets,
        "rolling_windows": [int(w) for w in fe["rolling_windows"]],
        "horizons": horizons,
        "train_split": "train",
        "adi_cutoff": 1.32,      # Wenya's cut-offs (scripts/03_segments_benchmarks.py lines 158-159)
        "cv2_cutoff": 0.49,
        "splits": {k: (v[0], v[1]) for k, v in cfg["splits"].items()},
        "drop_unclassified": True,   # Nov 18 decision: series with fewer than 2 train sales are left out
    }


def lag_name(offset):
    return "units_t" if offset == 0 else f"units_tm{offset}"


# ----------------------------------------------------------------------------------------------
# SQL
# ----------------------------------------------------------------------------------------------
def _w(frame):
    return f"(PARTITION BY store_nbr, item_nbr ORDER BY wk ROWS BETWEEN {frame})"


def series_feature_sql(st, panel="panel"):
    """Per-series window features and targets. Every frame is in rows, which equals weeks because
    each series has one row per week from its first sale to the panel end with no gaps (checked)."""
    W = "(PARTITION BY store_nbr, item_nbr ORDER BY wk)"
    cols = [
        "store_nbr::SMALLINT AS store_nbr", "item_nbr::INTEGER AS item_nbr", "wk", "split",
    ]
    # targets
    for h in st["horizons"]:
        f = _w(f"1 FOLLOWING AND {h} FOLLOWING")
        ok = f"count(*) OVER {f} = {h} AND NOT bool_or(exclude_week) OVER {f}"
        cols.append(f"CASE WHEN {ok} THEN sum(units) OVER {f} END::FLOAT AS y_{h}")
    for h in st["horizons"]:
        f = _w(f"1 FOLLOWING AND {h} FOLLOWING")
        ok = f"count(*) OVER {f} = {h} AND NOT bool_or(exclude_week) OVER {f}"
        cols.append(f"CASE WHEN {ok} THEN sum(units_capped) OVER {f} END::FLOAT AS y_{h}_capped")
    # fitting targets (Nov 18 decision): dry spell weeks count as their real zero sales; only
    # supply gap weeks and the panel end make them NULL
    for h in st["horizons"]:
        f = _w(f"1 FOLLOWING AND {h} FOLLOWING")
        ok = f"count(*) OVER {f} = {h} AND NOT bool_or(supply_gap) OVER {f}"
        cols.append(f"CASE WHEN {ok} THEN sum(units) OVER {f} END::FLOAT AS y_{h}_fit")
        cols.append(f"CASE WHEN {ok} THEN sum(units_capped) OVER {f} END::FLOAT AS y_{h}_fit_capped")
    for h in st["horizons"]:
        cols.append(f"(wk + INTERVAL {7 * h} DAY)::TIMESTAMP AS target_end_wk_{h}")
    for h in st["horizons"]:
        f = _w(f"1 FOLLOWING AND {h} FOLLOWING")
        cols.append(f"coalesce(bool_or(earthquake_week) OVER {f}, false) AS target_quake_{h}")
    # sales history known at the end of week t
    for o in st["lag_offsets"]:
        cols.append(("units" if o == 0 else f"lag(units, {o}) OVER {W}") + f"::FLOAT AS {lag_name(o)}")
    for w in st["rolling_windows"]:
        f = _w(f"{w - 1} PRECEDING AND CURRENT ROW")
        full = f"count(*) OVER {f} = {w}"
        clean = "CASE WHEN NOT exclude_week THEN units END"
        cols.append(f"CASE WHEN {full} THEN avg({clean}) OVER {f} END::FLOAT AS roll{w}_mean")
        cols.append(f"CASE WHEN {full} THEN stddev_samp({clean}) OVER {f} END::FLOAT AS roll{w}_std")
    for w in (13, 26):
        f = _w(f"{w - 1} PRECEDING AND CURRENT ROW")
        cols.append(f"CASE WHEN count(*) OVER {f} = {w} THEN "
                    f"avg(CASE WHEN NOT exclude_week THEN (units = 0)::DOUBLE END) OVER {f} END::FLOAT AS zero_share_{w}")
    f13 = _w("12 PRECEDING AND CURRENT ROW")
    cols += [
        f"CASE WHEN count(*) OVER {f13} = 13 THEN sum(exclude_week::INTEGER) OVER {f13} END::TINYINT AS n_excluded_13",
        "weeks_since_sale::SMALLINT AS weeks_since_sale_t",
        f"(row_number() OVER {W})::SMALLINT AS weeks_history",
        "exclude_week AS exclude_t",
        "(exclude_week AND NOT supply_gap) AS dry_spell_t",
        "supply_gap AS supply_gap_t",
        "item_coverage::FLOAT AS item_coverage_t",
    ]
    # last year: weeks t+1-52 .. t+h-52 = rows 51 .. 52-h preceding
    for h in st["horizons"]:
        f = _w(f"51 PRECEDING AND {52 - h} PRECEDING")
        cols.append(f"CASE WHEN count(*) OVER {f} = {h} THEN sum(units) OVER {f} END::FLOAT AS ly_{h}")
        cols.append(f"CASE WHEN count(*) OVER {f} = {h} THEN sum(exclude_week::INTEGER) OVER {f} END::TINYINT"
                    f" AS ly_excluded_{h}")
    # promotions (current and past only)
    f4 = _w("3 PRECEDING AND CURRENT ROW")
    cols += [
        "promo_days::TINYINT AS promo_days_t",
        f"CASE WHEN count(*) OVER {f4} = 4 THEN sum(promo_days) OVER {f4} END::TINYINT AS promo_days_4",
    ]
    return f"CREATE OR REPLACE TABLE series_feat AS SELECT {', '.join(cols)} FROM {panel}"


def calendar_feature_sql(calendar="calendar"):
    W = "(ORDER BY wk ROWS BETWEEN 1 FOLLOWING AND 4 FOLLOWING)"
    O = "(ORDER BY wk)"
    def nxt4(c):
        return f"CASE WHEN count(*) OVER {W} = 4 THEN sum({c}) OVER {W} END::TINYINT"
    fix = " ".join(f"WHEN wk = TIMESTAMP '{w}' THEN {v}" for w, v in EARTHQUAKE_EVENT_FIX.items())
    return f"""
    CREATE OR REPLACE TABLE cal_feat AS
    WITH calendar_c AS (
        SELECT * REPLACE (CASE {fix} ELSE national_event_days END AS national_event_days) FROM {calendar})
    SELECT wk,
           lead(national_holiday_days, 1) OVER {O}::TINYINT AS nat_holiday_days_next1,
           {nxt4('national_holiday_days')} AS nat_holiday_days_next4,
           lead(national_event_days, 1) OVER {O}::TINYINT AS nat_event_days_next1,
           {nxt4('national_event_days')} AS nat_event_days_next4,
           lead(payday_days, 1) OVER {O}::TINYINT AS payday_days_next1,
           {nxt4('payday_days')} AS payday_days_next4,
           lead(december_week, 1) OVER {O} AS december_next1,
           lead(week_of_year, 1) OVER {O}::TINYINT AS week_of_year_next1,
           earthquake_week AS earthquake_t,
           (100.0 * (oil_mean / lag(oil_mean, 1) OVER {O} - 1))::FLOAT AS oil_change_pct_t
    FROM calendar_c"""


def store_feature_sql(store_weekly="store_weekly"):
    O = "(PARTITION BY store_nbr ORDER BY wk)"
    N4 = "(PARTITION BY store_nbr ORDER BY wk ROWS BETWEEN 1 FOLLOWING AND 4 FOLLOWING)"
    P4 = "(PARTITION BY store_nbr ORDER BY wk ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)"
    mean4 = f"CASE WHEN count(transactions) OVER {P4} = 4 THEN avg(transactions) OVER {P4} END"
    return f"""
    CREATE OR REPLACE TABLE store_feat AS
    SELECT store_nbr::SMALLINT AS store_nbr, wk,
           lead(local_holiday_days, 1) OVER {O}::TINYINT AS local_holiday_days_next1,
           CASE WHEN count(*) OVER {N4} = 4 THEN sum(local_holiday_days) OVER {N4} END::TINYINT AS local_holiday_days_next4,
           transactions::FLOAT AS transactions_t,
           transaction_days::TINYINT AS transaction_days_t,
           ({mean4})::FLOAT AS transactions_mean4,
           (transactions / nullif({mean4}, 0))::FLOAT AS transactions_ratio4
    FROM {store_weekly}"""


def segment_sql(st, panel="panel"):
    """Wenya's rule (scripts/03_segments_benchmarks.py lines 63-191): train split, excluded weeks
    dropped, ADI = usable weeks / weeks with sales, CV2 = (sd/mean)^2 of the positive weeks (ddof 1),
    unclassified when ADI or CV2 is undefined (fewer than 2 selling weeks)."""
    a, c = st["adi_cutoff"], st["cv2_cutoff"]
    return f"""
    CREATE OR REPLACE TABLE seg AS
    WITH m AS (
        SELECT store_nbr::SMALLINT AS store_nbr, item_nbr::INTEGER AS item_nbr,
               count(*) AS n_weeks,
               count(*) FILTER (WHERE units > 0) AS n_pos,
               avg(units::DOUBLE) FILTER (WHERE units > 0) AS mpos,
               stddev_samp(units::DOUBLE) FILTER (WHERE units > 0) AS spos
        FROM {panel} WHERE split = '{st['train_split']}' AND NOT exclude_week GROUP BY 1, 2),
    r AS (
        SELECT store_nbr, item_nbr, n_weeks,
               CASE WHEN n_pos > 0 THEN n_weeks / n_pos END AS adi,
               CASE WHEN n_pos >= 2 AND mpos > 0 THEN (spos / mpos) ^ 2 END AS cv2
        FROM m)
    SELECT store_nbr, item_nbr, n_weeks::SMALLINT AS seg_n_weeks, adi::FLOAT AS seg_adi, cv2::FLOAT AS seg_cv2,
           CASE WHEN adi IS NULL OR cv2 IS NULL THEN 'unclassified'
                WHEN adi < {a} AND cv2 < {c} THEN 'smooth'
                WHEN adi < {a} THEN 'erratic'
                WHEN cv2 < {c} THEN 'intermittent'
                ELSE 'lumpy' END AS segment
    FROM r"""


def build_feature_tables(con, st, panel="panel", calendar="calendar", store_weekly="store_weekly",
                         items="items", stores="stores", sample="sample_series"):
    """Create table `features` from the named relations. `sample` may be None."""
    con.execute(series_feature_sql(st, panel))
    con.execute(calendar_feature_sql(calendar))
    con.execute(store_feature_sql(store_weekly))
    con.execute(segment_sql(st, panel))
    hs = st["horizons"]
    target_cols = ([f"s.y_{h}" for h in hs] + [f"s.y_{h}_capped" for h in hs]
                   + [c for h in hs for c in (f"s.y_{h}_fit", f"s.y_{h}_fit_capped")]
                   + [f"s.target_end_wk_{h}" for h in hs] + [f"s.target_quake_{h}" for h in hs])
    lag_cols = [f"s.{lag_name(o)}" for o in st["lag_offsets"]]
    roll_cols = []
    for w in st["rolling_windows"]:
        roll_cols += [f"s.roll{w}_mean", f"s.roll{w}_std"]
    ly_cols = [f"s.ly_{h}" for h in hs] + [f"s.ly_excluded_{h}" for h in hs]
    keep_series = ("WHERE coalesce(g.segment, 'unclassified') <> 'unclassified'"
                   if st.get("drop_unclassified", True) else "")
    in_sample = ("(smp.store_nbr IS NOT NULL) AS in_sample_3000" if sample else "false AS in_sample_3000")
    sample_join = (f"LEFT JOIN (SELECT DISTINCT store_nbr::SMALLINT AS store_nbr, item_nbr::INTEGER AS item_nbr FROM {sample}) smp "
                   "ON smp.store_nbr = s.store_nbr AND smp.item_nbr = s.item_nbr") if sample else ""
    con.execute(f"""
    CREATE OR REPLACE TABLE features AS
    SELECT s.store_nbr, s.item_nbr, s.wk, s.split,
           {', '.join(target_cols)},
           {', '.join(lag_cols)},
           {', '.join(roll_cols)},
           CASE WHEN s.roll13_mean > 0 THEN s.units_t / s.roll13_mean END::FLOAT AS units_ratio_13,
           CASE WHEN s.roll26_mean > 0 THEN s.roll4_mean / s.roll26_mean END::FLOAT AS trend_4_26,
           s.zero_share_13, s.zero_share_26, s.n_excluded_13, s.weeks_since_sale_t, s.weeks_history,
           s.exclude_t, s.dry_spell_t, s.supply_gap_t, s.item_coverage_t,
           {', '.join(ly_cols)},
           s.promo_days_t, s.promo_days_4,
           c.nat_holiday_days_next1, c.nat_holiday_days_next4, c.nat_event_days_next1, c.nat_event_days_next4,
           c.payday_days_next1, c.payday_days_next4,
           sf.local_holiday_days_next1, sf.local_holiday_days_next4,
           c.december_next1, c.week_of_year_next1, c.earthquake_t,
           sf.transactions_t, sf.transaction_days_t, sf.transactions_mean4, sf.transactions_ratio4,
           c.oil_change_pct_t,
           i.family, i.class::SMALLINT AS class, i.perishable,
           st.city, st.state, st.type AS store_type, st.cluster::TINYINT AS cluster,
           g.seg_n_weeks, g.seg_adi, g.seg_cv2, coalesce(g.segment, 'unclassified') AS segment,
           {in_sample}
    FROM series_feat s
    LEFT JOIN cal_feat c ON c.wk = s.wk
    LEFT JOIN store_feat sf ON sf.store_nbr = s.store_nbr AND sf.wk = s.wk
    LEFT JOIN {items} i ON i.item_nbr = s.item_nbr
    LEFT JOIN {stores} st ON st.store_nbr = s.store_nbr
    LEFT JOIN seg g ON g.store_nbr = s.store_nbr AND g.item_nbr = s.item_nbr
    {sample_join}
    {keep_series}""")


# ----------------------------------------------------------------------------------------------
# Independent recomputation used by the checks (plain numpy loops, no window functions)
# ----------------------------------------------------------------------------------------------
def recompute_series(g, st):
    """g: one series' panel rows sorted by wk. Returns a DataFrame of expected feature values."""
    u = g["units"].to_numpy(dtype=np.float64)
    uc = g["units_capped"].to_numpy(dtype=np.float64)
    ex = g["exclude_week"].to_numpy(dtype=bool)
    pr = g["promo_days"].to_numpy(dtype=np.float64)
    qk = g["earthquake_week"].to_numpy(dtype=bool)
    sg = g["supply_gap"].to_numpy(dtype=bool)
    n = len(u)
    out = {}
    nan = np.nan
    for h in st["horizons"]:
        y, yc, q = np.full(n, nan), np.full(n, nan), np.zeros(n, dtype=bool)
        for t in range(n):
            win = slice(t + 1, t + 1 + h)
            q[t] = qk[win].any()
            if t + h < n and not ex[win].any():
                y[t], yc[t] = u[win].sum(), uc[win].sum()
        out[f"y_{h}"], out[f"y_{h}_capped"], out[f"target_quake_{h}"] = y, yc, q
        yf, yfc = np.full(n, nan), np.full(n, nan)
        for t in range(n):
            win = slice(t + 1, t + 1 + h)
            if t + h < n and not sg[win].any():
                yf[t], yfc[t] = u[win].sum(), uc[win].sum()
        out[f"y_{h}_fit"], out[f"y_{h}_fit_capped"] = yf, yfc
    for o in st["lag_offsets"]:
        out[lag_name(o)] = np.array([u[t - o] if t - o >= 0 else nan for t in range(n)])
    for w in st["rolling_windows"]:
        m, s = np.full(n, nan), np.full(n, nan)
        for t in range(w - 1, n):
            vals = u[t - w + 1:t + 1][~ex[t - w + 1:t + 1]]
            if len(vals) >= 1:
                m[t] = vals.mean()
            if len(vals) >= 2:
                s[t] = vals.std(ddof=1)
        out[f"roll{w}_mean"], out[f"roll{w}_std"] = m, s
    for w in (13, 26):
        z = np.full(n, nan)
        for t in range(w - 1, n):
            vals = u[t - w + 1:t + 1][~ex[t - w + 1:t + 1]]
            if len(vals):
                z[t] = (vals == 0).mean()
        out[f"zero_share_{w}"] = z
    out["n_excluded_13"] = np.array([ex[t - 12:t + 1].sum() if t >= 12 else nan for t in range(n)])
    out["weeks_history"] = np.arange(1, n + 1, dtype=np.float64)
    for h in st["horizons"]:
        out[f"ly_{h}"] = np.array([u[t - 51:t - 51 + h].sum() if t - 51 >= 0 else nan for t in range(n)])
        out[f"ly_excluded_{h}"] = np.array([ex[t - 51:t - 51 + h].sum() if t - 51 >= 0 else nan for t in range(n)])
    out["units_ratio_13"] = np.where(out["roll13_mean"] > 0, u / np.where(out["roll13_mean"] > 0, out["roll13_mean"], 1), nan)
    out["trend_4_26"] = np.where(out["roll26_mean"] > 0, out["roll4_mean"] / np.where(out["roll26_mean"] > 0, out["roll26_mean"], 1), nan)
    out["dry_spell_t"] = (ex & ~sg).astype(np.float64)
    out["supply_gap_t"] = sg.astype(np.float64)
    out["promo_days_t"] = pr
    out["promo_days_4"] = np.array([pr[t - 3:t + 1].sum() if t >= 3 else nan for t in range(n)])
    out["weeks_since_sale_t"] = g["weeks_since_sale"].to_numpy(dtype=np.float64)
    return pd.DataFrame(out)


def _as_float(x):
    """Numeric, boolean or object (with None) array to float64 with NaN for missing."""
    try:
        return np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError):
        return np.array([np.nan if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) else float(v)
                         for v in x], dtype=np.float64)


def compare_frames(expected, actual, rtol=1e-4, atol=1e-3):
    """Return {column: mismatch_count}; NULL must match NULL exactly."""
    bad = {}
    for col in expected.columns:
        e = expected[col].to_numpy()
        a = actual[col].to_numpy()
        if e.dtype == bool:
            mism = int((e != a.astype(bool)).sum())
        else:
            e = _as_float(e)
            a = _as_float(a)
            en, an = np.isnan(e), np.isnan(a)
            close = np.isclose(np.nan_to_num(e), np.nan_to_num(a), rtol=rtol, atol=atol)
            mism = int(((en != an) | (~en & ~an & ~close)).sum())
        if mism:
            bad[col] = mism
    return bad


# ----------------------------------------------------------------------------------------------
# Checks on the full build
# ----------------------------------------------------------------------------------------------
def run_checks(con, st, src, feat_glob, sample_csv, n_series, seed):
    report, checks = {}, {}
    F = f"read_parquet('{feat_glob}')"
    P = src["panel"]

    n_panel = con.execute(f"SELECT count(*) FROM {P}").fetchone()[0]
    n_feat = con.execute(f"SELECT count(*) FROM {F}").fetchone()[0]
    con.execute(segment_sql(st, P))
    dropped = con.execute(f"""SELECT count(DISTINCT (p.store_nbr, p.item_nbr)), count(*) FROM {P} p
                              LEFT JOIN seg g ON g.store_nbr = p.store_nbr AND g.item_nbr = p.item_nbr
                              WHERE coalesce(g.segment, 'unclassified') = 'unclassified'""").fetchone()
    expected_rows = n_panel - (dropped[1] if st.get("drop_unclassified", True) else 0)
    checks["row_count_equals_panel_minus_unclassified"] = n_feat == expected_rows
    report["unclassified_series_dropped"] = int(dropped[0]) if st.get("drop_unclassified", True) else 0
    report["rows"] = n_feat
    report["series"] = con.execute(f"SELECT count(DISTINCT (store_nbr, item_nbr)) FROM {F}").fetchone()[0]

    dup = con.execute(f"SELECT count(*) - count(DISTINCT (store_nbr, item_nbr, wk)) FROM {F}").fetchone()[0]
    checks["keys_unique"] = dup == 0

    gaps = con.execute(f"""SELECT count(*) FROM (SELECT store_nbr, item_nbr, count(*) n,
                           datediff('week', min(wk), max(wk)) + 1 span FROM {P} GROUP BY 1, 2) WHERE n <> span""").fetchone()[0]
    checks["panel_weeks_contiguous"] = gaps == 0

    # Recompute every series-level column for random series
    rng = np.random.default_rng(seed)
    keys = con.execute(f"SELECT DISTINCT store_nbr, item_nbr FROM {F} ORDER BY 1, 2").df()
    pick = keys.iloc[np.sort(rng.choice(len(keys), size=min(n_series, len(keys)), replace=False))]
    con.register("pick_df", pick)
    pan = con.execute(f"""SELECT p.* FROM {P} p SEMI JOIN pick_df k ON p.store_nbr = k.store_nbr AND p.item_nbr = k.item_nbr
                          ORDER BY store_nbr, item_nbr, wk""").df()
    fea = con.execute(f"""SELECT f.* FROM {F} f SEMI JOIN pick_df k ON f.store_nbr = k.store_nbr AND f.item_nbr = k.item_nbr
                          ORDER BY store_nbr, item_nbr, wk""").df()
    con.unregister("pick_df")
    bad_total = {}
    for (s, i), g in pan.groupby(["store_nbr", "item_nbr"], sort=True):
        exp = recompute_series(g.reset_index(drop=True), st)
        act = fea[(fea.store_nbr == s) & (fea.item_nbr == i)].reset_index(drop=True)
        if len(act) != len(exp):
            bad_total["row_mismatch"] = bad_total.get("row_mismatch", 0) + 1
            continue
        for c, v in compare_frames(exp, act[exp.columns]).items():
            bad_total[c] = bad_total.get(c, 0) + v
    checks["series_features_match_direct_recompute"] = not bad_total
    report["recompute"] = {"series_checked": int(len(pick)), "rows_checked": int(len(pan)), "mismatches": bad_total}

    # Target nulls on the full panel, by a different method (running count of excluded weeks)
    leads = ", ".join(f"lead(cs, {h}) OVER w - cs AS ex_{h}, lead(cs, {h}) OVER w IS NULL AS past_{h}"
                      for h in st["horizons"])
    parts = ", ".join(f"sum(CASE WHEN (f.y_{h} IS NULL) <> (past_{h} OR ex_{h} > 0) THEN 1 ELSE 0 END) AS bad_{h}"
                      for h in st["horizons"])
    q = f"""
    WITH c AS (SELECT store_nbr::SMALLINT store_nbr, item_nbr::INTEGER item_nbr, wk,
                      sum(exclude_week::INTEGER) OVER (PARTITION BY store_nbr, item_nbr ORDER BY wk
                          ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cs FROM {P}),
         p AS (SELECT store_nbr, item_nbr, wk, {leads} FROM c
               WINDOW w AS (PARTITION BY store_nbr, item_nbr ORDER BY wk))
    SELECT {parts} FROM p JOIN {F} f USING (store_nbr, item_nbr, wk)"""
    bad = con.execute(q).fetchone()
    checks["target_nulls_exactly_where_expected"] = all(b == 0 for b in bad)
    # fitting targets: NULL exactly where the window is past the end or holds a supply gap week
    leads_f = ", ".join(f"lead(cs, {h}) OVER w - cs AS gp_{h}, lead(cs, {h}) OVER w IS NULL AS past_{h}"
                        for h in st["horizons"])
    parts_f = ", ".join(f"sum(CASE WHEN (f.y_{h}_fit IS NULL) <> (past_{h} OR gp_{h} > 0) THEN 1 ELSE 0 END)"
                        for h in st["horizons"])
    bad_f = con.execute(f"""
    WITH c AS (SELECT store_nbr::SMALLINT store_nbr, item_nbr::INTEGER item_nbr, wk,
                      sum(supply_gap::INTEGER) OVER (PARTITION BY store_nbr, item_nbr ORDER BY wk
                          ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cs FROM {P}),
         p AS (SELECT store_nbr, item_nbr, wk, {leads_f} FROM c
               WINDOW w AS (PARTITION BY store_nbr, item_nbr ORDER BY wk))
    SELECT {parts_f} FROM p JOIN {F} f USING (store_nbr, item_nbr, wk)""").fetchone()
    checks["fit_target_nulls_exactly_where_expected"] = all(b == 0 for b in bad_f)
    report["fit_target_null_mismatches"] = dict(zip([f"y_{h}_fit" for h in st["horizons"]], [int(b) for b in bad_f]))
    report["fit_target_non_null_rows"] = {f"y_{h}_fit": int(con.execute(f"SELECT count(y_{h}_fit) FROM {F}").fetchone()[0])
                                          for h in st["horizons"]}
    report["target_null_mismatches"] = dict(zip([f"y_{h}" for h in st["horizons"]], [int(b) for b in bad]))
    report["target_non_null_rows"] = {f"y_{h}": int(con.execute(f"SELECT count(y_{h}) FROM {F}").fetchone()[0])
                                      for h in st["horizons"]}
    end_bad = con.execute("SELECT " + " + ".join(
        f"(SELECT count(*) FROM {F} WHERE target_end_wk_{h} <> wk + INTERVAL {7 * h} DAY)" for h in st["horizons"]
    )).fetchone()[0]
    checks["target_end_week_correct"] = end_bad == 0

    # Calendar and store-week features: recompute in pandas for every week / store-week
    cal = con.execute(f"SELECT * FROM {src['calendar']} ORDER BY wk").df()
    for w, v in EARTHQUAKE_EVENT_FIX.items():
        cal.loc[cal.wk == pd.Timestamp(w), "national_event_days"] = v
    fc = con.execute(f"""SELECT DISTINCT wk, nat_holiday_days_next1, nat_holiday_days_next4, nat_event_days_next4, payday_days_next4,
                         december_next1, week_of_year_next1, earthquake_t, oil_change_pct_t FROM {F} ORDER BY wk""").df()
    exp = pd.DataFrame({
        "wk": cal.wk,
        "nat_holiday_days_next1": cal.national_holiday_days.shift(-1),
        "nat_holiday_days_next4": sum(cal.national_holiday_days.shift(-k) for k in range(1, 5)),
        "nat_event_days_next4": sum(cal.national_event_days.shift(-k) for k in range(1, 5)),
        "payday_days_next4": sum(cal.payday_days.shift(-k) for k in range(1, 5)),
        "december_next1": cal.december_week.shift(-1).astype(float),
        "week_of_year_next1": cal.week_of_year.shift(-1),
        "earthquake_t": cal.earthquake_week.astype(float),
        "oil_change_pct_t": 100 * (cal.oil_mean / cal.oil_mean.shift(1) - 1),
    })
    m = exp.merge(fc, on="wk", suffixes=("", "_f"))
    cal_bad = {c: int(v) for c, v in compare_frames(
        m[[c for c in exp.columns if c != "wk"]],
        m[[c + "_f" for c in exp.columns if c != "wk"]].set_axis([c for c in exp.columns if c != "wk"], axis=1)).items()}
    checks["calendar_features_match"] = (not cal_bad) and fc.wk.is_unique and len(m) == len(fc)
    report["calendar_mismatches"] = cal_bad

    sw = con.execute(f"SELECT * FROM {src['store_weekly']} ORDER BY store_nbr, wk").df()
    fs = con.execute(f"""SELECT DISTINCT store_nbr, wk, local_holiday_days_next4, transactions_t,
                         transactions_mean4, transactions_ratio4 FROM {F}""").df()
    exps = []
    for s, g in sw.groupby("store_nbr"):
        g = g.reset_index(drop=True)
        tr = g.transactions.astype(float)
        mean4 = tr.rolling(4, min_periods=4).mean()
        exps.append(pd.DataFrame({
            "store_nbr": s, "wk": g.wk,
            "local_holiday_days_next4": sum(g.local_holiday_days.shift(-k) for k in range(1, 5)),
            "transactions_t": tr, "transactions_mean4": mean4, "transactions_ratio4": tr / mean4}))
    exps = pd.concat(exps)
    m = exps.merge(fs, on=["store_nbr", "wk"], suffixes=("", "_f"))
    cols = ["local_holiday_days_next4", "transactions_t", "transactions_mean4", "transactions_ratio4"]
    st_bad = compare_frames(m[cols], m[[c + "_f" for c in cols]].set_axis(cols, axis=1))
    checks["store_week_features_match"] = not st_bad and len(m) == len(fs)
    report["store_week_mismatches"] = st_bad

    # National event days must not include the earthquake rows of the holidays file
    raw_h = src.get("raw_holidays")
    if raw_h and os.path.exists(raw_h):
        h = pd.read_csv(raw_h, parse_dates=["date"])
        h = h[(h.locale == "National") & (h.type == "Event") & (~h.transferred.astype(bool))
              & (~h.description.str.startswith("Terremoto"))]
        days = set(h.date)
        clean = pd.Series([sum((w + pd.Timedelta(days=d)) in days for d in range(7)) for w in cal.wk], index=cal.wk)
        fe = con.execute(f"SELECT DISTINCT wk, nat_event_days_next1 FROM {F} ORDER BY wk").df().set_index("wk")
        exp_next = clean.shift(-1).reindex(fe.index)
        ev_bad = int(((exp_next.fillna(-1) != fe.nat_event_days_next1.astype(float).fillna(-1))).sum())
        checks["event_days_exclude_earthquake"] = ev_bad == 0
        report["event_days_vs_raw_mismatches"] = ev_bad
    else:
        report["event_days_vs_raw_mismatches"] = "raw holidays_events.csv not found; check skipped"

    # No-look-ahead test on real series: perturb everything not known in advance after a cutoff
    leak = no_future_check(con, st, src, pick.head(40), seed)
    checks["no_feature_reads_future_weeks"] = leak["ok"]
    report["no_future_check"] = leak

    # Static columns complete
    nulls_static = con.execute(f"""SELECT count(*) FROM {F} WHERE family IS NULL OR class IS NULL OR perishable IS NULL
                                   OR city IS NULL OR store_type IS NULL OR cluster IS NULL OR segment IS NULL""").fetchone()[0]
    checks["static_columns_complete"] = nulls_static == 0

    # Segments vs Wenya's sample
    seg_report = {"available": False}
    if sample_csv and os.path.exists(sample_csv):
        smp = pd.read_csv(sample_csv)
        mine = con.execute(f"SELECT DISTINCT store_nbr, item_nbr, segment, seg_adi, seg_cv2, seg_n_weeks, in_sample_3000 FROM {F}").df()
        mm = smp.merge(mine, on=["store_nbr", "item_nbr"], how="left", suffixes=("_wenya", ""))
        mis = mm[mm.segment.isna() | (mm.segment != mm.segment_wenya)]
        adi_diff = float(np.nanmax(np.abs(mm.ADI - mm.seg_adi)))
        cv2_diff = float(np.nanmax(np.abs(mm.CV2 - mm.seg_cv2)))
        nweek_diff = int((mm.n_weeks != mm.seg_n_weeks).sum())
        seg_report = {
            "available": True, "sample_series": int(len(smp)), "found_in_features": int(mm.segment.notna().sum()),
            "segment_mismatches": int(len(mis)),
            "mismatch_rows": mis[["store_nbr", "item_nbr", "segment_wenya", "segment", "ADI", "seg_adi", "CV2", "seg_cv2"]]
                             .head(50).to_dict("records"),
            "max_abs_adi_diff": adi_diff, "max_abs_cv2_diff": cv2_diff, "n_weeks_mismatches": nweek_diff,
            "in_sample_3000_series": int(mine.in_sample_3000.sum()),
            "sample_segment_counts": smp.segment.value_counts().to_dict(),
        }
        checks["segments_match_wenya_sample"] = len(mis) == 0
        checks["in_sample_flag_matches_csv"] = int(mine.in_sample_3000.sum()) == len(smp.drop_duplicates(["store_nbr", "item_nbr"]))
    report["segment_vs_sample"] = seg_report
    report["segment_counts_all_series"] = dict(con.execute(
        f"SELECT segment, count(*) FROM (SELECT DISTINCT store_nbr, item_nbr, segment FROM {F}) GROUP BY 1 ORDER BY 2 DESC").fetchall())
    report["segment_shares_all_series"] = {k: round(v / report["series"], 4) for k, v in report["segment_counts_all_series"].items()}

    # Null rates per column
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {F}").fetchall()]
    expr = ", ".join(f"avg(({c} IS NULL)::DOUBLE)" for c in cols)
    rates = con.execute(f"SELECT {expr} FROM {F}").fetchone()
    report["null_rate"] = {c: round(float(r), 5) for c, r in zip(cols, rates)}
    report["null_rate_by_split"] = {}
    key_cols = [f"y_{h}" for h in st["horizons"]] + ["units_tm51", "roll26_mean", "ly_4", "transactions_mean4"]
    key_cols = [c for c in key_cols if c in cols]
    for row in con.execute(f"SELECT split, {', '.join(f'avg(({c} IS NULL)::DOUBLE)' for c in key_cols)} FROM {F} GROUP BY 1 ORDER BY 1").fetchall():
        report["null_rate_by_split"][row[0]] = {c: round(float(v), 5) for c, v in zip(key_cols, row[1:])}
    report["schema"] = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM {F}").fetchall()}
    return checks, report


def no_future_check(con, st, src, keys, seed):
    """Run the same SQL on a few real series twice: once as is, once with every input that is not
    known in advance (units, units_capped, promo_days, weeks_since_sale, exclude_week, item_coverage,
    transactions, oil) scrambled after a cutoff week. Features at origins <= cutoff must not change;
    targets whose window crosses the cutoff should change."""
    rng = np.random.default_rng(seed + 1)
    con.register("leak_keys", keys)
    base = con.execute(f"""SELECT p.* FROM {src['panel']} p SEMI JOIN leak_keys k
                           ON p.store_nbr = k.store_nbr AND p.item_nbr = k.item_nbr""").df()
    con.unregister("leak_keys")
    cal = con.execute(f"SELECT * FROM {src['calendar']}").df()
    sw = con.execute(f"SELECT * FROM {src['store_weekly']}").df()
    items = con.execute(f"SELECT * FROM {src['items']}").df()
    stores = con.execute(f"SELECT * FROM {src['stores']}").df()
    results = []
    for cutoff in ["2015-03-02", "2016-04-04", "2016-11-07"]:
        c = pd.Timestamp(cutoff)
        pert = base.copy()
        fut = pert.wk > c
        k = int(fut.sum())
        pert.loc[fut, "units"] = rng.gamma(1.0, 50.0, k).astype(np.float32)
        pert.loc[fut, "units_capped"] = pert.loc[fut, "units"]
        pert.loc[fut, "promo_days"] = rng.integers(0, 8, k).astype(np.int8)
        pert.loc[fut, "weeks_since_sale"] = rng.integers(0, 20, k).astype(np.int16)
        pert.loc[fut, "exclude_week"] = rng.random(k) < 0.3
        pert.loc[fut, "item_coverage"] = rng.random(k).astype(np.float32)
        cal_p, sw_p = cal.copy(), sw.copy()
        cal_p.loc[cal_p.wk > c, "oil_mean"] = rng.uniform(20, 120, int((cal_p.wk > c).sum())).astype(np.float32)
        sw_p.loc[sw_p.wk > c, "transactions"] = rng.integers(100, 30000, int((sw_p.wk > c).sum()))
        outs = []
        for pan, ca, s in [(base, cal, sw), (pert, cal_p, sw_p)]:
            tmp = duckdb.connect()
            tmp.execute("SET threads=1")
            for name, df in [("panel", pan), ("calendar", ca), ("store_weekly", s), ("items", items), ("stores", stores)]:
                tmp.register(name, df)
            build_feature_tables(tmp, st, sample=None)
            outs.append(tmp.execute("SELECT * FROM features ORDER BY store_nbr, item_nbr, wk").df())
            tmp.close()
        a, b = outs
        target_cols = [col for col in a.columns if col.startswith(("y_", "target_"))]
        skip = set(target_cols) | set(STATIC_TRAIN_COLUMNS) | {"store_nbr", "item_nbr", "wk", "split"}
        feat_cols = [col for col in a.columns if col not in skip]
        known = a.wk <= c
        changed = {}
        for col in feat_cols:
            x, y = a.loc[known, col], b.loc[known, col]
            diff = ~((x == y) | (x.isna() & y.isna()))
            if diff.any():
                changed[col] = int(diff.sum())
        cross = known & (a.wk + pd.Timedelta(weeks=1) > c)       # origin c itself: y_1 covers c+1
        tgt_changed = int(((a.loc[cross, "y_1"] != b.loc[cross, "y_1"]) | (a.loc[cross, "y_1"].isna() != b.loc[cross, "y_1"].isna())).sum())
        results.append({"cutoff": cutoff, "rows_at_or_before_cutoff": int(known.sum()),
                        "feature_columns_changed": changed, "origin_rows_with_y1_changed": tgt_changed,
                        "origin_rows_at_cutoff": int(cross.sum())})
    ok = all(not r["feature_columns_changed"] and r["origin_rows_with_y1_changed"] > 0 for r in results)
    return {"ok": ok, "series": int(len(keys)), "runs": results,
            "note": "static train-split columns (segment, seg_adi, seg_cv2, seg_n_weeks) are excluded by design"}


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=os.path.join("config", "project.yaml"))
    ap.add_argument("--processed", default=None, help="processed data dir (default: config data.processed_dir)")
    ap.add_argument("--out", default=None, help="output dir (default: <processed>/features)")
    ap.add_argument("--workdir", default=None, help="DuckDB database and spill dir (default: <out>/../features_work)")
    ap.add_argument("--sample-csv", default=None, help="Wenya's sample (default: <processed>/chosen_series_3000.csv)")
    ap.add_argument("--raw", default=None, help="raw data dir, only used to check event days (default: config data.raw_dir)")
    ap.add_argument("--spill-dir", default=None, help="DuckDB spill dir (default: <workdir>/spill)")
    ap.add_argument("--memory-limit", default="3GB")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--file-size", default="12MB", help="target parquet part size")
    ap.add_argument("--check-series", type=int, default=300)
    ap.add_argument("--keep-workdir", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    cfg = load_config(args.config)
    st = feature_settings(cfg)
    processed = args.processed or cfg["data"]["processed_dir"]
    out = args.out or os.path.join(processed, "features")
    work = args.workdir or os.path.join(os.path.dirname(os.path.abspath(out)), "features_work")
    sample_csv = args.sample_csv or os.path.join(processed, "chosen_series_3000.csv")
    os.makedirs(out, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    for f in glob.glob(os.path.join(out, "part-*.parquet")):
        os.remove(f)

    db = os.path.join(work, "features.duckdb")
    if os.path.exists(db):
        os.remove(db)
    con = duckdb.connect(db)
    con.execute(f"SET memory_limit='{args.memory_limit}'; SET threads={args.threads}; "
                f"SET temp_directory='{args.spill_dir or os.path.join(work, 'spill')}'; SET preserve_insertion_order=true;")

    def rp(p):
        return f"read_parquet('{os.path.join(processed, p)}')"
    src = {"panel": rp("panel/*.parquet"), "calendar": rp("calendar_weekly.parquet"),
           "store_weekly": rp("store_weekly.parquet"), "items": rp("items.parquet"), "stores": rp("stores.parquet"),
           "raw_holidays": os.path.join(args.raw or cfg["data"]["raw_dir"], "holidays_events.csv")}
    con.execute(f"CREATE OR REPLACE VIEW panel AS SELECT * FROM {src['panel']}")
    for k in ["calendar", "store_weekly", "items", "stores"]:
        con.execute(f"CREATE OR REPLACE VIEW {k} AS SELECT * FROM {src[k]}")
    has_sample = os.path.exists(sample_csv)
    if has_sample:
        con.execute(f"CREATE OR REPLACE TABLE sample_series AS SELECT store_nbr, item_nbr FROM read_csv_auto('{sample_csv}')")

    print("building features ...", flush=True)
    build_feature_tables(con, st, sample="sample_series" if has_sample else None)
    t_build = time.time() - t0
    print(f"  built in {t_build:.0f}s; writing parquet ...", flush=True)
    con.execute("SET threads=1")   # one writer, so FILE_SIZE_BYTES gives evenly sized parts
    con.execute(f"""COPY (SELECT * FROM features ORDER BY store_nbr, item_nbr, wk) TO '{out}'
                    (FORMAT parquet, COMPRESSION zstd, FILE_SIZE_BYTES '{args.file_size}',
                     ROW_GROUP_SIZE 61440, FILENAME_PATTERN 'part-{{i}}', OVERWRITE_OR_IGNORE true)""")
    con.execute(f"SET threads={args.threads}")
    for t in ["features", "series_feat"]:
        con.execute(f"DROP TABLE IF EXISTS {t}")
    con.execute("CHECKPOINT")
    t_write = time.time() - t0
    print(f"  written at {t_write:.0f}s; running checks ...", flush=True)

    feat_glob = os.path.join(out, "part-*.parquet")
    checks, report = run_checks(con, st, src, feat_glob, sample_csv if has_sample else None,
                                args.check_series, int(cfg["project"]["seed"]))
    con.close()
    parts = sorted(glob.glob(feat_glob), key=lambda p: int(p.rsplit("-", 1)[1].split(".")[0]))
    full = {
        "feature_version": FEATURE_VERSION,
        "config": args.config,
        "processed_dir": processed,
        "settings": {k: v for k, v in st.items() if k != "splits"},
        "origin_rule": "row = series x origin week t; order placed at end of week t; features use weeks <= t only "
                       "(calendar columns *_next1/_next4 read weeks t+1..t+4, known in advance)",
        "target_rule": "y_h = sum(units) over weeks t+1..t+h; NULL if any of those weeks is past the panel end or excluded. "
                       "y_h_fit (fitting only) is NULL only for the panel end or a supply gap week, so dry spell weeks count as 0",
        **report,
        "parts": [{"file": os.path.basename(p), "mb": round(os.path.getsize(p) / 1e6, 2)} for p in parts],
        "total_mb": round(sum(os.path.getsize(p) for p in parts) / 1e6, 1),
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "seconds": {"build": round(t_build, 1), "build_and_write": round(t_write, 1), "total": round(time.time() - t0, 1)},
    }
    with open(os.path.join(out, "features_report.json"), "w") as f:
        json.dump(full, f, indent=2, default=str)
    if not args.keep_workdir:
        shutil.rmtree(work, ignore_errors=True)
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"{len(parts)} parts, {full['total_mb']} MB, {full['seconds']['total']}s total")
    if not full["all_checks_passed"]:
        print("one or more checks failed; see features_report.json", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
