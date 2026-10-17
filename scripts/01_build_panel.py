"""Build the weekly item-store panel and side tables from the raw Favorita files.

Usage (from the repo root):
    python scripts/01_build_panel.py
    python scripts/01_build_panel.py --raw data/raw --out data/processed --config config/project.yaml

Inputs: the Kaggle files in data/raw, either as .csv or as the original .csv.7z archives
(train, items, stores, transactions, oil, holidays_events). The .7z files are extracted
automatically if the .csv is missing.

Outputs (data/processed):
    panel/part-*.parquet   one row per eligible item-store series and week (zero weeks filled)
    items.parquet          item attributes (family, class, perishable)
    stores.parquet         store attributes (city, state, type, cluster)
    calendar_weekly.parquet  week-level: split, earthquake, December, paydays, oil, national holidays
    store_weekly.parquet   store-week level: transactions, local and regional holidays
    build_report.json      row counts and the results of every check

All rules and dates come from config/project.yaml. Nothing in this script looks at test-period
data to decide which series to keep or how to clean them.
"""
import argparse
import json
import os
import sys
import time

import duckdb
import yaml


def extract_if_needed(raw_dir, name):
    csv_path = os.path.join(raw_dir, f"{name}.csv")
    if os.path.exists(csv_path):
        return csv_path
    archive = csv_path + ".7z"
    if not os.path.exists(archive):
        sys.exit(f"Missing {csv_path} and {archive}. Download the Kaggle files into {raw_dir}.")
    import py7zr
    print(f"extracting {archive}", flush=True)
    with py7zr.SevenZipFile(archive, "r") as z:
        z.extractall(raw_dir)
    return csv_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--config", default="config/project.yaml")
    ap.add_argument("--workdir", default="data/interim", help="scratch folder for the temporary DuckDB file")
    ap.add_argument("--part-size", default="15MB", help="target size of each panel file")
    args = ap.parse_args()

    t0 = time.time()
    cfg = yaml.safe_load(open(args.config))
    d, el, fl, sp = cfg["data"], cfg["eligibility"], cfg["flags"], cfg["splits"]
    os.makedirs(os.path.join(args.out, "panel"), exist_ok=True)
    for f in os.listdir(os.path.join(args.out, "panel")):
        os.remove(os.path.join(args.out, "panel", f))

    files = {n: extract_if_needed(args.raw, n) for n in
             ["train", "items", "stores", "transactions", "oil", "holidays_events"]}

    os.makedirs(args.workdir, exist_ok=True)
    db_path = os.path.join(args.workdir, "build.duckdb")
    if os.path.exists(db_path):
        os.remove(db_path)
    con = duckdb.connect(db_path)   # file-backed so large steps can spill to disk on 8 GB laptops
    con.execute("SET preserve_insertion_order=true;")
    fams = ", ".join("'" + f.replace("'", "''") + "'" for f in d["families_included"])
    bad = ", ".join(str(s) for s in d["stores_excluded"])
    W0, W1 = d["window_start"], d["window_end"]
    report = {"config": args.config}

    for n in ["items", "stores", "transactions", "oil", "holidays_events"]:
        con.execute(f"CREATE TABLE {n} AS SELECT * FROM read_csv_auto('{files[n]}')")

    # 1. daily rows in scope
    con.execute(f"""
        CREATE TABLE daily AS
        SELECT t.date, t.store_nbr, t.item_nbr, t.unit_sales, t.onpromotion
        FROM read_csv('{files['train']}', header=true,
             columns={{'id':'BIGINT','date':'DATE','store_nbr':'SMALLINT','item_nbr':'INTEGER',
                      'unit_sales':'DOUBLE','onpromotion':'VARCHAR'}}) t
        JOIN items i USING (item_nbr)
        WHERE t.date BETWEEN DATE '{W0}' AND DATE '{W1}'
          AND i.family IN ({fams}) AND t.store_nbr NOT IN ({bad})""")
    report["daily_rows_in_scope"] = con.execute("SELECT count(*) FROM daily").fetchone()[0]
    report["promo_blank_rows"] = con.execute(
        "SELECT count(*) FROM daily WHERE onpromotion IS NULL OR onpromotion = ''").fetchone()[0]

    # 2. weekly totals: demand = positive sales only; returns kept separately
    con.execute("""
        CREATE TABLE weekly AS
        SELECT store_nbr, item_nbr, date_trunc('week', date)::DATE AS wk,
               sum(CASE WHEN unit_sales > 0 THEN unit_sales ELSE 0 END) AS units,
               sum(CASE WHEN unit_sales < 0 THEN -unit_sales ELSE 0 END) AS returns,
               count(*) AS sold_days,
               sum(CASE WHEN onpromotion = 'True' THEN 1 ELSE 0 END) AS promo_days
        FROM daily GROUP BY 1, 2, 3""")

    # 3. every series in scope, zero-filled from its first sale to the end of the window
    con.execute(f"""
        CREATE TABLE spans AS
        SELECT store_nbr, item_nbr, min(wk) AS first_wk FROM weekly WHERE units > 0 GROUP BY 1, 2;
        CREATE TABLE cal AS
        SELECT unnest(generate_series(DATE '{W0}', DATE '{W1}' - INTERVAL 6 DAY, INTERVAL 7 DAY))::DATE AS wk;
        CREATE TABLE grid AS
        SELECT s.store_nbr, s.item_nbr, c.wk,
               coalesce(w.units, 0) AS units, coalesce(w.returns, 0) AS returns,
               coalesce(w.sold_days, 0) AS sold_days, coalesce(w.promo_days, 0) AS promo_days
        FROM spans s JOIN cal c ON c.wk >= s.first_wk
        LEFT JOIN weekly w USING (store_nbr, item_nbr, wk)""")

    # 4. supply-gap flag: same-week share of stores selling the item (all series in scope)
    con.execute(f"""
        CREATE TABLE coverage AS
        SELECT item_nbr, wk, avg(CASE WHEN units > 0 THEN 1.0 ELSE 0.0 END) AS item_coverage,
               count(*) AS item_stores
        FROM grid GROUP BY 1, 2""")

    # 5. eligibility: enough history before calibration and still selling just before it
    con.execute(f"""
        CREATE TABLE eligible AS
        SELECT s.store_nbr, s.item_nbr FROM spans s
        WHERE s.first_wk <= DATE '{el['first_sale_by']}'
          AND EXISTS (SELECT 1 FROM weekly w WHERE w.store_nbr = s.store_nbr AND w.item_nbr = s.item_nbr
                      AND w.units > 0 AND w.wk BETWEEN DATE '{el['active_window_start']}' AND DATE '{el['active_window_end']}')""")

    # 6. typical selling week before calibration (median of weeks with sales), for the extreme flag
    cal_start = sp["calib"][0]
    con.execute(f"""
        CREATE TABLE typical AS
        SELECT g.store_nbr, g.item_nbr, median(g.units) AS typical_week
        FROM grid g JOIN eligible USING (store_nbr, item_nbr)
        WHERE g.units > 0 AND g.wk < DATE '{cal_start}' GROUP BY 1, 2""")

    split_case = "CASE " + " ".join(
        f"WHEN g.wk BETWEEN DATE '{a}' AND DATE '{b}' THEN '{k}'" for k, (a, b) in sp.items()) + " END"
    quake = f"g.wk BETWEEN DATE '{fl['earthquake_start']}' AND DATE '{fl['earthquake_end']}'"
    december = "(month(g.wk) = 12 OR month(g.wk + INTERVAL 6 DAY) = 12)"
    no_cap = []
    if fl.get("never_cap_december", True):
        no_cap.append(december)
    if fl.get("never_cap_earthquake", True):
        no_cap.append(quake)
    no_cap_sql = " OR ".join(no_cap) if no_cap else "false"
    k = fl["extreme_multiple"]

    # 7. final panel for eligible series
    con.execute(f"""
        CREATE TABLE panel AS
        WITH runs AS (
            SELECT g.*, sum(CASE WHEN g.units > 0 THEN 1 ELSE 0 END)
                       OVER (PARTITION BY g.store_nbr, g.item_nbr ORDER BY g.wk) AS run_id
            FROM grid g JOIN eligible USING (store_nbr, item_nbr))
        SELECT g.store_nbr::SMALLINT AS store_nbr, g.item_nbr::INTEGER AS item_nbr, g.wk::TIMESTAMP AS wk,
               g.units::REAL AS units,
               (CASE WHEN g.units >= {k} * t.typical_week AND NOT ({no_cap_sql})
                     THEN {k} * t.typical_week ELSE g.units END)::REAL AS units_capped,
               (g.units >= {k} * t.typical_week) AS is_extreme,
               g.returns::REAL AS returns,
               g.sold_days::TINYINT AS sold_days, g.promo_days::TINYINT AS promo_days,
               (row_number() OVER (PARTITION BY g.store_nbr, g.item_nbr, g.run_id ORDER BY g.wk) - 1)::SMALLINT
                   AS weeks_since_sale,
               c.item_coverage::REAL AS item_coverage,
               (g.units = 0 AND c.item_coverage < {fl['supply_gap_max_coverage']}
                    AND c.item_stores >= {fl['supply_gap_min_stores']}) AS supply_gap,
               t.typical_week::REAL AS typical_week,
               {split_case} AS split,
               ({quake}) AS earthquake_week
        FROM runs g
        JOIN typical t USING (store_nbr, item_nbr)
        JOIN coverage c USING (item_nbr, wk)
        ORDER BY g.store_nbr, g.item_nbr, g.wk""")
    con.execute(f"""
        ALTER TABLE panel ADD COLUMN exclude_week BOOLEAN;
        UPDATE panel SET exclude_week = supply_gap OR weeks_since_sale >= {fl['long_gap_weeks']};""")

    # 8. side tables
    con.execute(f"""
        COPY (SELECT item_nbr, family, class, perishable::BOOLEAN AS perishable FROM items
              WHERE family IN ({fams}) ORDER BY item_nbr) TO '{args.out}/items.parquet' (FORMAT parquet);
        COPY (SELECT * FROM stores WHERE store_nbr NOT IN ({bad}) ORDER BY store_nbr)
              TO '{args.out}/stores.parquet' (FORMAT parquet);""")

    con.execute(f"""
        CREATE TABLE days AS SELECT unnest(generate_series(DATE '{W0}', DATE '{W1}', INTERVAL 1 DAY))::DATE AS date;
        CREATE TABLE oil_daily AS
        SELECT d.date, last_value(o.dcoilwtico IGNORE NULLS) OVER (ORDER BY d.date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS oil
        FROM (SELECT unnest(generate_series(DATE '2013-01-01', DATE '{W1}', INTERVAL 1 DAY))::DATE AS date) d
        LEFT JOIN oil o ON o.date = d.date;
        CREATE TABLE hol AS
        SELECT date, type, locale, locale_name FROM holidays_events
        WHERE transferred = false AND type IN ('Holiday', 'Transfer', 'Additional', 'Bridge', 'Event');""")
    g_split = split_case.replace("g.wk", "c.wk")
    con.execute(f"""
        COPY (
          SELECT c.wk::TIMESTAMP AS wk, {g_split} AS split,
                 (c.wk BETWEEN DATE '{fl['earthquake_start']}' AND DATE '{fl['earthquake_end']}') AS earthquake_week,
                 (month(c.wk) = 12 OR month(c.wk + INTERVAL 6 DAY) = 12) AS december_week,
                 weekofyear(c.wk)::TINYINT AS week_of_year,
                 (SELECT count(*) FROM days x WHERE x.date BETWEEN c.wk AND c.wk + INTERVAL 6 DAY
                    AND (day(x.date) = 15 OR x.date = last_day(x.date)))::TINYINT AS payday_days,
                 (SELECT avg(oil) FROM oil_daily o WHERE o.date BETWEEN c.wk AND c.wk + INTERVAL 6 DAY)::REAL AS oil_mean,
                 (SELECT count(DISTINCT h.date) FROM hol h WHERE h.locale = 'National' AND h.type <> 'Event'
                    AND h.date BETWEEN c.wk AND c.wk + INTERVAL 6 DAY)::TINYINT AS national_holiday_days,
                 (SELECT count(DISTINCT h.date) FROM hol h WHERE h.locale = 'National' AND h.type = 'Event'
                    AND h.date BETWEEN c.wk AND c.wk + INTERVAL 6 DAY)::TINYINT AS national_event_days
          FROM cal c ORDER BY c.wk) TO '{args.out}/calendar_weekly.parquet' (FORMAT parquet)""")
    con.execute(f"""
        COPY (
          SELECT s.store_nbr, c.wk::TIMESTAMP AS wk,
                 (SELECT sum(t.transactions) FROM transactions t WHERE t.store_nbr = s.store_nbr
                    AND t.date BETWEEN c.wk AND c.wk + INTERVAL 6 DAY)::INTEGER AS transactions,
                 (SELECT count(*) FROM transactions t WHERE t.store_nbr = s.store_nbr
                    AND t.date BETWEEN c.wk AND c.wk + INTERVAL 6 DAY)::TINYINT AS transaction_days,
                 (SELECT count(DISTINCT h.date) FROM hol h
                    WHERE h.locale IN ('Local', 'Regional') AND h.locale_name IN (s.city, s.state)
                      AND h.date BETWEEN c.wk AND c.wk + INTERVAL 6 DAY)::TINYINT AS local_holiday_days
          FROM stores s CROSS JOIN cal c WHERE s.store_nbr NOT IN ({bad})
          ORDER BY s.store_nbr, c.wk) TO '{args.out}/store_weekly.parquet' (FORMAT parquet)""")

    con.execute(f"""COPY panel TO '{args.out}/panel' (FORMAT parquet, COMPRESSION zstd,
                    FILE_SIZE_BYTES '{args.part_size}', FILENAME_PATTERN 'part-{{i}}', OVERWRITE_OR_IGNORE true)""")

    # 9. checks
    checks = {}
    q1 = lambda s: con.execute(s).fetchone()
    checks["families_match_config"] = q1(f"SELECT count(DISTINCT family) FROM items WHERE family IN ({fams})")[0] == len(d["families_included"])
    tot_daily = q1("""SELECT sum(CASE WHEN d.unit_sales > 0 THEN d.unit_sales ELSE 0 END)
                      FROM daily d JOIN eligible USING (store_nbr, item_nbr)""")[0]
    tot_panel = q1("SELECT sum(units::DOUBLE) FROM panel")[0]
    checks["units_preserved"] = abs(tot_daily - tot_panel) / tot_daily < 1e-6
    checks["keys_unique"] = q1("SELECT count(*) = count(DISTINCT (store_nbr, item_nbr, wk)) FROM panel")[0]
    checks["no_week_gaps"] = q1("""SELECT count(*) = 0 FROM (SELECT datediff('week', lag(wk) OVER (PARTITION BY store_nbr, item_nbr ORDER BY wk), wk) AS step
                                   FROM panel) WHERE step IS NOT NULL AND step <> 1""")[0]
    checks["no_negative_units"] = q1("SELECT min(units) >= 0 FROM panel")[0]
    checks["every_week_has_split"] = q1("SELECT count(*) = 0 FROM panel WHERE split IS NULL")[0]
    checks["capped_never_above_raw"] = q1("SELECT count(*) = 0 FROM panel WHERE units_capped > units")[0]

    r = con.execute("""SELECT count(*), count(DISTINCT (store_nbr, item_nbr)), count(DISTINCT item_nbr), count(DISTINCT store_nbr),
                              min(wk), max(wk), avg(CASE WHEN units = 0 THEN 1.0 ELSE 0 END),
                              avg(supply_gap::INT), avg(exclude_week::INT), avg(is_extreme::INT),
                              avg(CASE WHEN units_capped < units THEN 1.0 ELSE 0 END)
                       FROM panel""").fetchone()
    report.update({
        "panel_rows": r[0], "series": r[1], "items": r[2], "stores": r[3],
        "first_week": str(r[4]), "last_week": str(r[5]),
        "zero_week_share": round(r[6], 4), "supply_gap_share": round(r[7], 4),
        "excluded_week_share": round(r[8], 4), "extreme_week_share": round(r[9], 5),
        "capped_week_share": round(r[10], 5),
        "series_in_scope_before_eligibility": q1("SELECT count(*) FROM spans")[0],
        "returns_units_in_panel": round(q1("SELECT sum(returns::DOUBLE) FROM panel")[0], 1),
        "checks": checks, "all_checks_passed": all(checks.values()),
        "seconds": round(time.time() - t0, 1),
    })
    with open(os.path.join(args.out, "build_report.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))
    con.close()
    os.remove(db_path)
    if not report["all_checks_passed"]:
        sys.exit("One or more checks failed; see build_report.json")


if __name__ == "__main__":
    main()
