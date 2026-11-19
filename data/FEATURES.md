# Feature table

One row per series (store_nbr, item_nbr) and forecast origin week t, for every week of the panel:
10,001,735 rows, 57,576 series, 93 columns, 44 zstd parquet parts (622 MB). All 14 build checks pass
(`features_report.json`, written next to the parts). Version 1.1 (Nov 19, 2026) adds the fitting
targets that keep dry spell zeros, the dry spell and supply gap flags, two ratio columns and last
year's skipped-week counts, and drops the 18 series that cannot be given a segment (Nov 18 decisions).

Build it from the repo root (about 2 minutes, DuckDB capped at 3 GB and 2 threads; it needs about
5 GB of free disk for its work files, and `--spill-dir` puts the spill files on another disk):

```
python scripts/05_build_features.py                 # writes data/processed/features/
python scripts/05_build_features.py --out DIR       # or anywhere else
python -m pytest tests/test_features.py -q          # synthetic timing tests (16 tests)
```

Load it with `src/load_features.py`:

```python
import sys; sys.path.append("src")
from load_features import load_features, training_targets, feature_columns
df = load_features(sample_csv="data/processed/chosen_series_3000.csv", horizons=[2])  # 518k rows, ~100 MB
fit = training_targets(df, h=2, splits=["train"])                    # fold 1 training rows
val = training_targets(df, h=2, splits=["val1"], score=True)
X, y = fit[feature_columns(df)], fit["target"]
```

Do not load all 10 million rows with every column into pandas on a laptop. Filter to the sample, pick
columns with `columns=[...]`, or keep only the horizon you are fitting with `horizons=[h]`.

## Timing rules

The order is placed at the end of week t (Sunday night). Everything that happened in week t and
before is known. Weeks are Monday to Sunday and labeled by the Monday, as in the panel.

| What | Weeks it reads | Why it is allowed |
|---|---|---|
| Targets `y_h` | t+1 to t+h | This is what we forecast. An order at the end of week t with lead time L covers L weeks (agreed t+L rule), so `y_L` is the demand that order has to cover |
| Sales history, promotions, exclusion flags | t and earlier | Known when the order is placed |
| Last year `ly_h` | t+1-52 to t+h-52 | Already happened (51 or more weeks ago) |
| Transactions and oil | t and earlier | Week t is over when the order is placed. Same-week values are used, see open question 1 |
| Holidays, paydays, December, week of year (`*_next1`, `*_next4`) | t+1 to t+4 | Calendar facts known in advance |
| Static columns | none (fixed per series) | Item and store attributes. `segment` and `seg_*` come from the whole train split, see below |

Lag names count back from the origin: `units_t` is week t, `units_tm1` is week t-1, and so on. The
config's `lag_weeks: [1, 2, 3, 4, 8, 13, 26, 52]` is read as "the k-th most recent known week", so
lag 1 is week t and lag 52 is week t-51.

A rolling window of w weeks covers weeks t-w+1 to t. Rolling values are NULL until the series has w
weeks of history (series start at their first sale, between 2014-04-07 and 2014-08-18). Rolling mean,
standard deviation and zero share leave out excluded weeks inside the window, so an empty-shelf week
does not pull the demand level down; `n_excluded_13` tells the model how many were left out.

## Columns

Keys and masks

| Column | Type | Meaning |
|---|---|---|
| store_nbr, item_nbr, wk | int16, int32, timestamp | Series and origin week t |
| split | text | Split of the origin week (train, val1, val2, val3, calib, test) |
| y_1 .. y_4 | float32 | Units sold in weeks t+1 .. t+h. NULL if any of those weeks is past the panel end (2017-08-07) or has exclude_week = true |
| y_1_capped .. y_4_capped | float32 | Same sum using units_capped. Training option only; score on y_h. NULL in the same rows as y_h |
| y_1_fit .. y_4_fit | float32 | **Fitting target** (Nov 18 decision). Same sum of raw units, but weeks inside a long dry spell count as their real zero sales. NULL only when the window is past the panel end or holds a supply gap week. `training_targets` uses it when fitting |
| y_1_fit_capped .. y_4_fit_capped | float32 | Same as y_h_fit using units_capped. Fitting option only |
| target_end_wk_1 .. 4 | timestamp | Last week in the target window (t + h weeks). Used to drop rows whose target reaches into a later split |
| target_quake_1 .. 4 | bool | The target window touches an earthquake week (2016-04-11 to 2016-05-30). Drop these from model selection |

Sales history (known at the end of week t)

| Column | Type | Meaning |
|---|---|---|
| units_t, units_tm1, units_tm2, units_tm3 | float32 | Units in weeks t, t-1, t-2, t-3 (config lags 1 to 4). Raw units, excluded weeks included as 0 |
| units_tm7, units_tm12, units_tm25, units_tm51 | float32 | Units in weeks t-7, t-12, t-25, t-51 (config lags 8, 13, 26, 52) |
| roll4_mean, roll8_mean, roll13_mean, roll26_mean | float32 | Mean units over the last 4, 8, 13, 26 weeks ending at t, excluded weeks left out |
| roll4_std .. roll26_std | float32 | Sample standard deviation (ddof 1) over the same weeks; NULL with fewer than 2 usable weeks |
| zero_share_13, zero_share_26 | float32 | Share of zero-sale weeks over the last 13 and 26 weeks, excluded weeks left out |
| n_excluded_13 | int8 | Excluded weeks among the last 13 |
| weeks_since_sale_t | int16 | Panel weeks_since_sale at week t (0 if the item sold in week t) |
| weeks_history | int16 | Weeks since the series' first sale, counting week t (1 in the first week) |
| exclude_t | bool | exclude_week at week t (a supply gap or a dry spell week) |
| dry_spell_t | bool | Week t is skipped because the item has gone 8 or more weeks without a sale at this store (and it is not a supply gap) |
| supply_gap_t | bool | Week t is a supply gap: no sale while fewer than 25% of the stores carrying the item sold it |
| item_coverage_t | float32 | Share of the stores carrying the item that sold it in week t |
| ly_1 .. ly_4 | float32 | Units over weeks t+1-52 .. t+h-52 (the same h weeks last year). ly_1 equals units_tm51. Skipped weeks are inside as their raw zeros |
| ly_excluded_1 .. ly_excluded_4 | int8 | Number of skipped weeks inside last year's window for ly_h. Seasonal naive should fall back (for example to MA-4) when this is above 0 |
| units_ratio_13 | float32 | units_t / roll13_mean: this week against the usual week. NULL when roll13_mean is NULL or 0 |
| trend_4_26 | float32 | roll4_mean / roll26_mean: short-term against long-term level. NULL when roll26_mean is NULL or 0 |

Promotions

| Column | Type | Meaning |
|---|---|---|
| promo_days_t | int8 | Promotion days in week t (only counted on days with a sale, so biased upward toward selling weeks) |
| promo_days_4 | int8 | Promotion days over weeks t-3 to t |

No future promotion columns. The promotion flag only exists on days with a sale, so "promotion next
week" would tell the model that the item sold next week, which leaks the target.

Calendar for the coming weeks (known in advance)

| Column | Type | Meaning |
|---|---|---|
| nat_holiday_days_next1, nat_holiday_days_next4 | int8 | National holiday days in week t+1, and summed over t+1 .. t+4 |
| nat_event_days_next1, nat_event_days_next4 | int8 | National event days (Mother's Day, Black Friday, Cyber Monday, World Cup matches), same windows. The earthquake rows of the holidays file are removed, see below |
| payday_days_next1, payday_days_next4 | int8 | Paydays (15th and last day of the month), same windows |
| local_holiday_days_next1, local_holiday_days_next4 | int8 | City or province holidays for the store, same windows |
| december_next1 | bool | Week t+1 is a December week |
| week_of_year_next1 | int8 | Week of year of week t+1 |
| earthquake_t | bool | Week t is an earthquake week (2016-04-11 to 2016-05-30) |

The holidays file lists the earthquake itself as a national event every day from 2016-04-16 to
2016-05-16 ("Terremoto Manabi"), so `calendar_weekly.national_event_days` is 2 to 7 in those weeks.
Used as "events next week" that would tell the model about the earthquake a week early. The build
replaces those six weeks with the count without the earthquake rows (`EARTHQUAKE_EVENT_FIX` in the
script: 0 everywhere except 1 for Mother's Day in the week of 2016-05-02) and checks it against the
raw file when `data/raw/holidays_events.csv` exists.

The `_next` columns are NULL in the last 1 to 4 weeks of the panel because the calendar file ends
there; those rows have NULL targets anyway.

Store traffic and oil (week t and before)

| Column | Type | Meaning |
|---|---|---|
| transactions_t | float32 | Store transactions in week t (store 53 has no transactions in its first 7 weeks, before any of its series start, so never NULL in the table) |
| transaction_days_t | int8 | Days with a transaction record in week t (below 7 in Christmas and New Year weeks) |
| transactions_mean4 | float32 | Mean weekly transactions over weeks t-3 to t |
| transactions_ratio4 | float32 | transactions_t / transactions_mean4 |
| oil_change_pct_t | float32 | Percent change of the weekly mean oil price, week t vs week t-1 |

Static

| Column | Type | Meaning |
|---|---|---|
| family, class, perishable | text, int16, bool | From items.parquet |
| city, state, store_type, cluster | text, text, text, int8 | From stores.parquet (store_type is the `type` column) |
| seg_n_weeks, seg_adi, seg_cv2 | int16, float32, float32 | Usable train weeks, ADI and CV2 from Wenya's rule |
| segment | text | smooth, erratic, intermittent, lumpy or unclassified (Wenya's rule, below) |
| in_sample_3000 | bool | Series is in chosen_series_3000.csv |

Segment rule, copied from `scripts/03_segments_benchmarks.py` lines 63 to 191: take the train split,
drop excluded weeks (`training_rows`), ADI = usable weeks / weeks with sales, CV2 = (sd / mean)^2 of
the positive weeks with ddof 1, cut-offs ADI 1.32 and CV2 0.49, unclassified when ADI or CV2 is
undefined (fewer than 2 selling weeks). Result for all series: smooth 49,591 (86.1%), erratic 4,835
(8.4%), intermittent 1,844 (3.2%), lumpy 1,306 (2.3%), unclassified 18. All 3,000 sample series get
the same segment as chosen_series_3000.csv (0 mismatches, largest ADI difference 2e-7, CV2 7.6e-6).

The segment uses the whole train split, so for an origin inside train it carries information from
later train weeks. That is fine for grouping models and for reporting by segment, and fine as an
input when scoring val, calib or test (all after train). If you want a strictly "as of week t" input
set, use `feature_columns(df, include_static_train=False)`.

## Training per fold without leakage

The rule: a row can be used for fitting only if its whole target window lies inside the weeks the
fold is allowed to see. `training_targets(df, h, splits)` applies it. When fitting it uses `y_h_fit`
(dry spell zeros kept, Nov 18 decision; pass `keep_dry_spell_zeros=False` for the old rule). When
scoring (`score=True`) it always uses `y_h`, so skipped weeks are never graded. It keeps rows whose origin is
in `splits`, whose `y_h` is not NULL, and whose `target_end_wk_h` is on or before the last week of
the latest split listed.

Example for h = 2: the train origin 2015-11-02 has a target covering 2015-11-09 and 2015-11-16, and
2015-11-16 is the first week of val1. It is dropped from fold 1 training, and comes back in fold 2
once val1 is part of the training data.

Scoring uses `score=True`. It picks rows by the weeks being forecast instead of the origin week: the
first target week t+1 must be in the scored block and the whole window must end inside it. So the
origin 2015-11-09 (the last train week) is graded for val1 at h = 1, and every week of each block is
scored, the same weeks the benchmarks use. `score=True` drops earthquake windows by default and does
not allow `capped=True`. Check: val1 at h = 1 has 729,617 scoring rows (673,467 with the old
origin-based rule), and the 3,000 sample has 107,874 rows over val1 to val3 at h = 1 with earthquake
weeks kept, the same count as the benchmark scoring in scripts/03_segments_benchmarks.py.

| Fold | Fit on | Score on |
|---|---|---|
| 1 | `training_targets(df, h, ["train"])` | `training_targets(df, h, ["val1"], score=True)` |
| 2 | `training_targets(df, h, ["train", "val1"])` | `training_targets(df, h, ["val2"], score=True)` |
| 3 | `training_targets(df, h, ["train", "val1", "val2"])` | `training_targets(df, h, ["val3"], score=True)` |
| Calibration | `training_targets(df, h, ["train", "val1", "val2", "val3"])` | `training_targets(df, h, ["calib"], score=True)` |
| Test | keep the model fitted through val3 frozen | `training_targets(df, h, ["test"], score=True)` |

Things to keep in mind:

1. Fit a separate model (or a horizon column) for each h. A row's `y_3` is not the same window as
   its `y_2`, and the end-of-split cut depends on h.
2. Scoring rows need their whole target window inside the scored block. With `score=True` the
   first scored origin is the week before the block, so every week of the block is graded, and no
   val1 score uses val2 weeks. Every method must be scored on these same rows.
3. NULL targets are excluded weeks or past the panel end; never fill them with 0.
4. Do not compute anything from the whole panel and join it back as a feature (for example a series
   mean over all weeks, or `typical_week` from the panel, which uses weeks up to 2016-08-14). Those
   leak later weeks into earlier folds. That is why `typical_week` and `is_extreme` are not features.
5. `y_h_capped` is for fitting only. Scores, safety stock errors and the simulator use raw `y_h`.
6. With `drop_earthquake=True` (the default when `score=True`) every target window touching
   2016-04-11 to 2016-05-30 is dropped, as agreed for model selection. Pass
   `drop_earthquake=False` to keep them for the RQ4 earthquake analysis.

Rows available at each horizon (non-NULL target, whole panel): y_1 9,664,890; y_2 9,574,312;
y_3 9,486,560; y_4 9,400,236. Fitting targets: y_1_fit 9,786,960 (122,070 more rows than y_1, all
dry spell zeros); y_2_fit 9,704,981; y_3_fit 9,625,740; y_4_fit 9,547,762. In the 3,000 sample at h = 2: fold 1 fit 209,839 rows, fold 1 score
31,897, fold 2 fit 244,380, fold 3 score 25,471.

## Checks

`scripts/05_build_features.py` writes `features_report.json` and exits with code 1 if any check fails.
Result of the full run (Nov 19, 2026; 117 s):

| Check | Result |
|---|---|
| Row count equals panel rows minus the 18 unclassified series (10,001,735) | pass |
| Keys (store_nbr, item_nbr, wk) unique | pass |
| Panel weeks contiguous per series (so a row frame equals a week frame) | pass |
| 300 random series (52,125 rows): every lag, rolling, ratio, zero share, excluded count, flag, last-year, promotion and target value (fitting targets included) equals a plain numpy recomputation, NULLs included | pass, 0 mismatches |
| y_h NULL exactly where a window is past the end or holds an excluded week, all rows, checked by a different method (running count of excluded weeks) | pass, 0 mismatches |
| y_h_fit NULL exactly where a window is past the end or holds a supply gap week, all rows, same method | pass, 0 mismatches |
| target_end_wk_h = wk + h weeks | pass |
| Calendar features equal a pandas recomputation for every week | pass |
| Store-week features equal a pandas recomputation for every store-week | pass |
| Next-week national event days equal a count from raw/holidays_events.csv with the earthquake rows removed | pass, 0 mismatches |
| No look-ahead: on 40 real series, scrambling units, promotions, flags, coverage, transactions and oil after a cutoff (2015-03-02, 2016-04-04, 2016-11-07) changes no feature at origins up to the cutoff, and does change the targets | pass |
| Static columns complete | pass |
| Segments equal chosen_series_3000.csv for all 3,000 series | pass, 0 mismatches |
| in_sample_3000 flags exactly 3,000 series | pass |

The report also lists the NULL rate of every column, overall and by split. Most NULLs are history
that does not exist yet: `units_tm51` and `ly_h` are NULL for 62% of train rows (the first year), and
`roll26_*` for 31% of train rows. After train they are almost never NULL.

`tests/test_features.py` repeats the timing checks on a small synthetic panel (lags, rolling windows
with excluded weeks, targets and their NULLs, last year, masks, calendar and store-week columns,
the segment rule, a look-ahead test by perturbing future weeks, and the loader and fold helper).

## Notes agreed or settled (Nov 18 and 19)

1. **The 18 unclassified series are dropped.** They sold in fewer than 2 train weeks, so their
   segment cannot be computed. The panel has 57,594 series; the table has 57,576. None are in the
   3,000 sample.
2. **Dry spell zeros are kept for fitting** (`y_h_fit`) and skipped for scoring and the simulator.
   Revisit if the first ML forecasts look odd for items coming out of a long dry spell.
3. **Store 53 transactions.** Store 53 opened partway through the data, and `store_weekly` has NULL
   (not 0) transactions for the 7 weeks before it opened: 0 would mean open with no customers. No
   feature row is affected, because none of store 53's series start before it opened. Keep the
   NULLs if the panel is rebuilt.
4. **Cap level.** `units_capped` caps a week at 10 times the series' typical selling week (the
   median of its selling weeks before calib, so it uses weeks up to 2016-08-14), never in December
   or earthquake weeks. 386 of the 4.76 million train weeks would be capped differently with a
   train-only typical week, so the effect on fold 1 is negligible. Capped targets are for fitting
   only.
5. **Earthquake weeks when fitting.** The earthquake windows are not dropped from fitting by
   default (fold 3 and the final fit through val3 include them). They are dropped from scoring by
   default. To fit without them, pass `drop_earthquake=True` when fitting.
6. **Same-week transactions and oil are allowed.** Week t is over when the order is placed, so
   `transactions_t` and `oil_change_pct_t` are known. The config line
   `same_week_transactions_and_oil_allowed: false` is out of date and changes with the config update
   (item 12 in the Proposed Changes doc).
7. **The table lives in the Drive Data folder**, next to the panel. No public deployment.

## Open questions for review

1. Same-week transactions and oil. `config/project.yaml` says
   `same_week_transactions_and_oil_allowed: false`, written when the origin was not pinned down. With
   the order placed at the end of week t, week t transactions are known, so the table uses them
   (`transactions_t`, `oil_change_pct_t` for t vs t-1). If we keep the config rule, drop
   `transactions_t` and `transactions_ratio4` and shift the rest one week. The config line should be
   updated either way.
2. Earthquake flag for week t+1 is not included. Nobody could know on 2016-04-10 that an earthquake
   would hit on April 16, so a t+1 flag would be look-ahead for the first week and a post hoc label
   for the rest. Only `earthquake_t` is in. For RQ4 the masks `target_quake_h` mark the affected rows.
3. Wenya's segment rule drops excluded weeks before computing ADI, which removes long zero runs and
   moves some series toward smooth (noted in the Oct 21 review). The table follows her rule exactly
   so the segments match her sample. If the rule changes, rerun the build; nothing else changes.
4. Rolling stats leave out excluded weeks but lags keep raw units (0 in an excluded week). The
   alternative is to set lags to NULL in excluded weeks. Raw lags plus `exclude_t` and
   `n_excluded_13` let the model learn it; I would keep it.
5. Full-window rule: rolling values wait for w weeks of history instead of averaging fewer weeks.
   This only affects the first months of train. A min-periods version is a one-line change.
6. Horizons come from the config as 1 plus `forecasting.cumulative_horizons_weeks` [2, 3, 4], which
   matches L = 1 to 4. `inventory.lead_times_weeks` in the config still says [1, 2, 3] and
   arrival t+L+1; that is the known pending config update and does not change this table.
7. Where the table lives. It is 474 MB, too big for Git, like the panel. This copy is local only and
   has not been shared. Options: the Data folder on Drive with the panel, or everyone rebuilds it in
   about 2 minutes from the panel.
8. Items sold by weight (meats, poultry, some deli) are in kilograms with decimals in both features
   and targets. No rounding is applied here; rounding belongs in the simulator.
9. This file is ignored by Git as it stands: `.gitignore` has `data/*` with only `data/README.md`
   let through. To commit it, add `!data/FEATURES.md` to `.gitignore` (or move it to the repo root
   or a docs folder). I did not edit `.gitignore`.
10. `nat_event_days` in `calendar_weekly.parquet` itself still counts the earthquake days. The table
   fixes it on the fly; the cleaner fix is in `scripts/01_build_panel.py` (drop descriptions starting
   with "Terremoto" from the event count) at the next panel rebuild.
