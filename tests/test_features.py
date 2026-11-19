"""Synthetic tests for the timing logic in scripts/05_build_features.py and src/load_features.py.

Run from the repo root:  python -m pytest tests/test_features.py -q
"""
import importlib.util
import os
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
_spec = importlib.util.spec_from_file_location("build_features", os.path.join(ROOT, "scripts", "05_build_features.py"))
bf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bf)
from load_features import load_features, training_targets, feature_columns  # noqa: E402

W0 = pd.Timestamp("2014-04-07")
N_WEEKS = 80
WEEKS = pd.date_range(W0, periods=N_WEEKS, freq="7D")
QUAKE = set(WEEKS[60:63])
ST = {
    "lag_offsets": [0, 1, 2, 3, 7, 12, 25, 51],
    "rolling_windows": [4, 8, 13, 26],
    "horizons": [1, 2, 3, 4],
    "train_split": "train",
    "adi_cutoff": 1.32,
    "cv2_cutoff": 0.49,
}


def split_of(wk):
    return "train" if wk < WEEKS[40] else ("val1" if wk < WEEKS[60] else "val2")


def make_inputs(seed=0):
    """Three series: a full-history one, one starting at week 5, and one with excluded weeks."""
    rng = np.random.default_rng(seed)
    rows = []
    for store, item, start in [(1, 100, 0), (1, 200, 5), (2, 100, 0)]:
        n = N_WEEKS - start
        units = rng.poisson(6, n).astype(np.float32)
        units[rng.random(n) < 0.15] = 0
        excl = np.zeros(n, dtype=bool)
        gap = np.zeros(n, dtype=bool)
        if store == 2:
            units[20:31] = 0
            excl[27:31] = True                        # weeks 8+ of a zero run
            units[50] = 0
            excl[50] = True                           # supply gap
            gap[50] = True
        wss, run = [], 0
        for x in units:
            run = 0 if x > 0 else run + 1
            wss.append(run)
        for k in range(n):
            wk = WEEKS[start + k]
            rows.append({"store_nbr": store, "item_nbr": item, "wk": wk, "units": units[k],
                         "units_capped": min(units[k], 8.0), "promo_days": int(rng.integers(0, 8)),
                         "weeks_since_sale": wss[k], "exclude_week": bool(excl[k]), "supply_gap": bool(gap[k]),
                         "item_coverage": float(rng.random()), "split": split_of(wk),
                         "earthquake_week": wk in QUAKE})
    panel = pd.DataFrame(rows)
    panel["store_nbr"] = panel.store_nbr.astype("int16")
    panel["item_nbr"] = panel.item_nbr.astype("int32")
    panel["units"] = panel.units.astype("float32")
    panel["units_capped"] = panel.units_capped.astype("float32")
    panel["promo_days"] = panel.promo_days.astype("int8")
    panel["weeks_since_sale"] = panel.weeks_since_sale.astype("int16")
    calendar = pd.DataFrame({
        "wk": WEEKS, "split": [split_of(w) for w in WEEKS], "earthquake_week": [w in QUAKE for w in WEEKS],
        "december_week": [w.month == 12 for w in WEEKS], "week_of_year": [w.isocalendar()[1] for w in WEEKS],
        "payday_days": rng.integers(0, 3, N_WEEKS), "oil_mean": rng.uniform(40, 100, N_WEEKS).astype(np.float32),
        "national_holiday_days": rng.integers(0, 2, N_WEEKS), "national_event_days": rng.integers(0, 2, N_WEEKS)})
    store_weekly = pd.DataFrame([{"store_nbr": s, "wk": w, "transactions": int(rng.integers(5000, 9000)),
                                  "transaction_days": 7, "local_holiday_days": int(rng.integers(0, 2))}
                                 for s in (1, 2) for w in WEEKS])
    items = pd.DataFrame({"item_nbr": [100, 200], "family": ["DAIRY", "GROCERY I"], "class": [1, 2],
                          "perishable": [True, False]})
    stores = pd.DataFrame({"store_nbr": [1, 2], "city": ["Quito", "Ambato"], "state": ["Pichincha", "Tungurahua"],
                           "type": ["D", "A"], "cluster": [13, 14]})
    return dict(panel=panel, calendar=calendar, store_weekly=store_weekly, items=items, stores=stores)


def build(inp):
    con = duckdb.connect()
    for name, df in inp.items():
        con.register(name, df)
    bf.build_feature_tables(con, ST, sample=None)
    out = con.execute("SELECT * FROM features ORDER BY store_nbr, item_nbr, wk").df()
    con.close()
    return out


@pytest.fixture(scope="module")
def inputs():
    return make_inputs()


@pytest.fixture(scope="module")
def feats(inputs):
    return build(inputs)


def series(df, store, item):
    return df[(df.store_nbr == store) & (df.item_nbr == item)].reset_index(drop=True)


def test_one_row_per_series_week(inputs, feats):
    assert len(feats) == len(inputs["panel"])
    assert not feats.duplicated(["store_nbr", "item_nbr", "wk"]).any()


def test_lags_name_the_kth_most_recent_week(inputs, feats):
    p, f = series(inputs["panel"], 1, 100), series(feats, 1, 100)
    t = 60
    assert f.units_t[t] == p.units[t]                       # lag 1 = week t itself
    assert f.units_tm1[t] == p.units[t - 1]
    assert f.units_tm7[t] == p.units[t - 7]                 # lag 8
    assert f.units_tm51[t] == p.units[t - 51]               # lag 52
    assert np.isnan(f.units_tm51[50])                       # before history starts
    late = series(feats, 1, 200)                            # starts at week 5
    assert np.isnan(late.units_tm1[0]) and late.weeks_history[0] == 1


def test_rolling_uses_last_w_weeks_and_skips_excluded(inputs, feats):
    p, f = series(inputs["panel"], 2, 100), series(feats, 2, 100)
    t = 33                                                  # window 30..33 holds excluded week 30
    win = p.iloc[t - 3:t + 1]
    clean = win.units[~win.exclude_week]
    assert f.roll4_mean[t] == pytest.approx(clean.mean())
    assert f.roll4_std[t] == pytest.approx(clean.std(ddof=1))
    assert np.isnan(f.roll26_mean[24]) and not np.isnan(f.roll26_mean[25])   # needs a full window
    assert f.n_excluded_13[t] == p.exclude_week.iloc[t - 12:t + 1].sum()
    assert np.isnan(f.roll4_mean[30])                       # all four weeks 27..30 excluded


def test_full_recompute_matches(inputs, feats):
    for (s, i), g in inputs["panel"].groupby(["store_nbr", "item_nbr"]):
        exp = bf.recompute_series(g.sort_values("wk").reset_index(drop=True), ST)
        act = series(feats, s, i)[exp.columns]
        assert bf.compare_frames(exp, act) == {}


def test_targets_sum_next_h_weeks_and_null_correctly(inputs, feats):
    p, f = series(inputs["panel"], 2, 100), series(feats, 2, 100)
    t = 10
    for h in (1, 2, 3, 4):
        assert f[f"y_{h}"][t] == pytest.approx(p.units.iloc[t + 1:t + 1 + h].sum())
        assert f[f"y_{h}_capped"][t] == pytest.approx(p.units_capped.iloc[t + 1:t + 1 + h].sum())
        assert f[f"target_end_wk_{h}"][t] == p.wk[t] + pd.Timedelta(weeks=h)
    # week 50 is excluded: origins 46..49 lose y_4, origin 49 loses every horizon
    assert np.isnan(f.y_1[49]) and np.isnan(f.y_4[46]) and not np.isnan(f.y_4[45])
    assert not np.isnan(f.y_1[48]) and np.isnan(f.y_2[48])
    # past the panel end
    n = len(f)
    assert np.isnan(f.y_1[n - 1]) and np.isnan(f.y_4[n - 4]) and not np.isnan(f.y_4[n - 5])
    assert not np.isnan(f.y_3[n - 4])


def test_last_year_window(inputs, feats):
    p, f = series(inputs["panel"], 1, 100), series(feats, 1, 100)
    t = 70
    for h in (1, 2, 3, 4):                                  # weeks t+1-52 .. t+h-52
        assert f[f"ly_{h}"][t] == pytest.approx(p.units.iloc[t - 51:t - 51 + h].sum())
    assert f.ly_1[t] == f.units_tm51[t]
    assert np.isnan(f.ly_1[50]) and not np.isnan(f.ly_1[51])


def test_masks_split_and_earthquake(inputs, feats):
    f = series(feats, 1, 100)
    assert (f.split == [split_of(w) for w in f.wk]).all()
    assert f.target_quake_4[56] and not f.target_quake_4[55]   # 56+4 = 60, first quake week
    assert f.target_quake_1[59] and not f.target_quake_1[62]
    assert f.earthquake_t[60] and not f.earthquake_t[59]


def test_calendar_and_store_week(inputs, feats):
    cal, sw = inputs["calendar"], inputs["store_weekly"]
    f = series(feats, 1, 100)
    t = 20
    assert f.nat_holiday_days_next1[t] == cal.national_holiday_days[t + 1]
    assert f.payday_days_next4[t] == cal.payday_days[t + 1:t + 5].sum()
    assert f.week_of_year_next1[t] == cal.week_of_year[t + 1]
    assert f.oil_change_pct_t[t] == pytest.approx(100 * (cal.oil_mean[t] / cal.oil_mean[t - 1] - 1), rel=1e-5)
    s1 = sw[sw.store_nbr == 1].reset_index(drop=True)
    assert f.transactions_t[t] == s1.transactions[t]
    assert f.transactions_mean4[t] == pytest.approx(s1.transactions[t - 3:t + 1].mean())
    assert f.local_holiday_days_next4[t] == s1.local_holiday_days[t + 1:t + 5].sum()
    assert pd.isna(f.nat_holiday_days_next4[N_WEEKS - 2])   # calendar ends


def test_no_feature_reads_future_weeks(inputs, feats):
    """Scramble every input that is not known in advance after a cutoff: features at origins up to
    the cutoff must not move, targets whose window crosses the cutoff must."""
    rng = np.random.default_rng(5)
    for cut_idx in (30, 55):
        cut = WEEKS[cut_idx]
        pert = {k: v.copy() for k, v in inputs.items()}
        p = pert["panel"]
        fut = p.wk > cut
        k = int(fut.sum())
        p.loc[fut, "units"] = rng.gamma(1.0, 40.0, k).astype(np.float32)
        p.loc[fut, "units_capped"] = p.loc[fut, "units"]
        p.loc[fut, "promo_days"] = rng.integers(0, 8, k).astype(np.int8)
        p.loc[fut, "weeks_since_sale"] = rng.integers(0, 20, k).astype(np.int16)
        p.loc[fut, "exclude_week"] = rng.random(k) < 0.4
        p.loc[fut, "item_coverage"] = rng.random(k)
        pert["calendar"].loc[pert["calendar"].wk > cut, "oil_mean"] = 1.0
        pert["store_weekly"].loc[pert["store_weekly"].wk > cut, "transactions"] = 1
        g = build(pert)
        known = feats.wk <= cut
        targets = [c for c in feats.columns if c.startswith(("y_", "target_"))]
        cols = [c for c in feats.columns if c not in targets and c not in bf.STATIC_TRAIN_COLUMNS]
        a, b = feats.loc[known, cols], g.loc[known, cols]
        assert a.equals(b) or ((a == b) | (a.isna() & b.isna())).all().all()
        at_cut = feats.wk == cut
        assert (feats.loc[at_cut, "y_1"].values != g.loc[at_cut, "y_1"].values).any()


def test_segment_rule():
    """ADI = usable train weeks / selling weeks; CV2 from positive weeks with ddof 1."""
    inp = make_inputs()
    p = inp["panel"]
    s = p[(p.store_nbr == 1) & (p.item_nbr == 100)].copy()
    s = s[s.wk < WEEKS[40]].reset_index(drop=True)
    s["units"] = np.float32(0)
    s.loc[::2, "units"] = np.where(np.arange(len(s.loc[::2])) % 2 == 0, 10, 30)  # ADI 2, CV2 0.25
    s.loc[39, "units"] = 0
    s["exclude_week"] = False
    s.loc[1, "exclude_week"] = True                         # dropped from the usable weeks
    con = duckdb.connect()
    con.register("panel", s)
    con.execute(bf.segment_sql(ST, "panel"))
    seg = con.execute("SELECT * FROM seg").df().iloc[0]
    pos = s.units[(s.units > 0) & ~s.exclude_week]
    assert seg.seg_n_weeks == 39
    assert seg.seg_adi == pytest.approx(39 / len(pos))
    assert seg.seg_cv2 == pytest.approx((pos.std(ddof=1) / pos.mean()) ** 2)
    assert seg.segment == "intermittent"
    # fewer than two selling weeks: unclassified
    s2 = s.copy()
    s2["units"] = np.float32(0)
    s2.loc[0, "units"] = 5
    con.register("panel2", s2)
    con.execute(bf.segment_sql(ST, "panel2"))
    assert con.execute("SELECT segment FROM seg").fetchone()[0] == "unclassified"


def test_loader_and_training_targets(tmp_path, feats):
    d = tmp_path / "features"
    d.mkdir()
    con = duckdb.connect()
    con.register("f", feats)
    con.execute(f"COPY (SELECT * FROM f) TO '{d}/part-0.parquet' (FORMAT parquet)")
    con.close()
    df = load_features(str(d), horizons=[2])
    assert "y_2" in df.columns and "y_1" not in df.columns and "target_end_wk_2" in df.columns
    assert str(df.split.dtype) == "category"
    small = load_features(str(d), columns=["units_t", "y_3"], horizons=[])
    assert list(small.columns) == ["store_nbr", "item_nbr", "wk", "split", "y_3", "units_t"]
    sample = tmp_path / "s.csv"
    pd.DataFrame({"store_nbr": [2], "item_nbr": [100]}).to_csv(sample, index=False)
    assert set(load_features(str(d), sample_csv=str(sample)).store_nbr) == {2}

    # synthetic split boundaries (no config file)
    import load_features as lf
    old = lf.DEFAULT_SPLITS
    lf.DEFAULT_SPLITS = {"train": (str(WEEKS[0].date()), str(WEEKS[39].date())),
                         "val1": (str(WEEKS[40].date()), str(WEEKS[59].date())),
                         "val2": (str(WEEKS[60].date()), str(WEEKS[-1].date()))}
    try:
        tr = training_targets(df, 2, ["train"], config_path=None)
        assert tr.target_end_wk_2.max() <= WEEKS[39]          # no target reaches into val1
        assert tr.wk.max() == WEEKS[37]
        tr2 = training_targets(df, 2, ["train", "val1"], config_path=None)
        assert (tr2.wk == WEEKS[38]).any()                    # usable once val1 is in training
        v2 = training_targets(df, 2, ["val2"], config_path=None, drop_earthquake=True)
        assert not v2.target_quake_2.any()
        assert "target" in tr.columns and tr.target.notna().all()
        # default fitting rows still skip earthquake filtering unless asked
        assert training_targets(df, 2, ["val2"], config_path=None).target_quake_2.any()

        # score=True grades every week of the block, starting with the first one
        df = load_features(str(d), horizons=[1, 2])
        for h in (1, 2):
            sc = training_targets(df, h, ["val1"], config_path=None, score=True)
            first_target = sc.wk + pd.Timedelta(weeks=1)
            assert first_target.min() == WEEKS[40]                         # first val1 week is graded
            assert (first_target >= WEEKS[40]).all()                       # nothing before the block
            assert sc[f"target_end_wk_{h}"].max() <= WEEKS[59]              # nothing past the block
            assert (sc.wk == WEEKS[39]).any()                              # origin in last train week
        sc1 = training_targets(df, 1, ["val1"], config_path=None, score=True)
        old_rows = training_targets(df, 1, ["val1"], config_path=None, drop_earthquake=False)
        assert len(sc1) > len(old_rows)                                    # the old mode missed a week
        graded = set((sc1.wk + pd.Timedelta(weeks=1)).unique())
        assert graded == set(WEEKS[40:60])                                 # all 20 val1 weeks graded
        # scoring drops earthquake windows by default and never uses capped targets
        sv2 = training_targets(df, 1, ["val2"], config_path=None, score=True)
        assert not sv2.target_quake_1.any()
        with pytest.raises(ValueError):
            training_targets(df, 1, ["val1"], config_path=None, score=True, capped=True)
    finally:
        lf.DEFAULT_SPLITS = old
    assert "y_2" not in feature_columns(df) and "units_t" in feature_columns(df)


def test_fit_targets_keep_dry_spell_zeros(inputs, feats):
    p, f = series(inputs["panel"], 2, 100), series(feats, 2, 100)
    assert np.isnan(f.y_1[26]) and f.y_1_fit[26] == 0             # week 27 is a dry spell week
    assert np.isnan(f.y_4[25]) and f.y_4_fit[25] == p.units[26:30].sum()
    assert np.isnan(f.y_1[49]) and np.isnan(f.y_1_fit[49])        # week 50 is a supply gap
    assert f.dry_spell_t[27] and not f.supply_gap_t[27]
    assert f.supply_gap_t[50] and not f.dry_spell_t[50]
    assert (f.y_2_fit_capped <= f.y_2_fit + 1e-6).all() or f.y_2_fit.isna().any()
    ok = f.y_1.notna()
    assert (f.y_1[ok] == f.y_1_fit[ok]).all()                      # same wherever y_1 exists


def test_ratio_and_last_year_excluded_columns(inputs, feats):
    p, f = series(inputs["panel"], 2, 100), series(feats, 2, 100)
    t = 60
    assert f.units_ratio_13[t] == pytest.approx(f.units_t[t] / f.roll13_mean[t])
    assert f.trend_4_26[t] == pytest.approx(f.roll4_mean[t] / f.roll26_mean[t])
    assert f.ly_excluded_4[78] == p.exclude_week.iloc[27:31].sum()   # last year's weeks 27..30
    assert f.ly_excluded_1[60] == int(p.exclude_week[9])


def test_unclassified_series_are_dropped(inputs):
    extra = inputs["panel"][(inputs["panel"].store_nbr == 1) & (inputs["panel"].item_nbr == 200)].copy()
    extra["store_nbr"] = np.int16(2)
    extra["item_nbr"] = np.int32(200)
    extra["units"] = np.float32(0)
    extra.loc[extra.index[3], "units"] = 5                         # one train sale only
    inp = dict(inputs, panel=pd.concat([inputs["panel"], extra], ignore_index=True))
    out = build(inp)
    assert not ((out.store_nbr == 2) & (out.item_nbr == 200)).any()
    assert len(out) == len(inputs["panel"])


def test_fit_mode_uses_fit_targets(tmp_path, feats):
    import load_features as lf
    old = lf.DEFAULT_SPLITS
    lf.DEFAULT_SPLITS = {"train": (str(WEEKS[0].date()), str(WEEKS[39].date())),
                         "val1": (str(WEEKS[40].date()), str(WEEKS[59].date())),
                         "val2": (str(WEEKS[60].date()), str(WEEKS[-1].date()))}
    try:
        fit = training_targets(feats, 1, ["train"], config_path=None)
        strict = training_targets(feats, 1, ["train"], config_path=None, keep_dry_spell_zeros=False)
        assert len(fit) > len(strict)                              # dry spell weeks added back
        assert (fit.target == fit.y_1_fit).all()
        sc = training_targets(feats, 1, ["val1"], config_path=None, score=True)
        assert (sc.target == sc.y_1).all()                         # grading always uses y_h
    finally:
        lf.DEFAULT_SPLITS = old


def test_earthquake_not_counted_as_known_event():
    """The holidays file lists the earthquake as a national event; next-week event counts must not
    see it, but Mother's Day (2016-05-08) stays."""
    wks = pd.date_range("2016-03-28", periods=10, freq="7D")
    raw_counts = {"2016-04-11": 2, "2016-04-18": 7, "2016-04-25": 7, "2016-05-02": 7, "2016-05-09": 7, "2016-05-16": 1}
    cal = pd.DataFrame({"wk": wks, "split": "val2", "earthquake_week": False, "december_week": False,
                        "week_of_year": [w.isocalendar()[1] for w in wks], "payday_days": 0, "oil_mean": 50.0,
                        "national_holiday_days": 0,
                        "national_event_days": [raw_counts.get(str(w.date()), 0) for w in wks]})
    con = duckdb.connect()
    con.register("calendar", cal)
    con.execute(bf.calendar_feature_sql("calendar"))
    out = con.execute("SELECT * FROM cal_feat ORDER BY wk").df().set_index("wk")
    assert out.loc["2016-04-04", "nat_event_days_next1"] == 0          # no earthquake look-ahead
    assert out.loc["2016-04-25", "nat_event_days_next1"] == 1          # Mother's Day week
    assert out.loc["2016-04-04", "nat_event_days_next4"] == 1          # weeks 04-11..05-02: Mother's Day only
